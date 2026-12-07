"""Authorized local deployment + durable polling. Credentials stay in ignored .env."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

if not __package__:  # executed as a script (e.g. by Windows Task Scheduler): make repo importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import dotenv_values, load_dotenv
from src.common import ROOT, atomic_json, load_config, sha256

TASK_NAME = "FongbeKaggleWatcher"
# No flashing console windows when git is spawned from the windowless scheduled watcher.
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}

CONFIG = "data/configs/training/proposal01.yaml"


def experiment_config(experiment):
    """bash/experiments/<experiment>.sh trains data/configs/training/<experiment>.yaml."""
    path = f"data/configs/training/{experiment}.yaml"
    if not (ROOT / path).is_file() or not (ROOT / f"bash/experiments/{experiment}.sh").is_file():
        raise RuntimeError(f"Unknown experiment {experiment!r}: need {path} and bash/experiments/{experiment}.sh")
    return path


GMT7 = timezone(timedelta(hours=7))  # user-facing times (docs, logs) are reported in GMT+7


def gmt7(value=None):
    """Format a UTC ISO string (or now) as 'YYYY-MM-DD HH:MM GMT+7' for human-facing notes."""
    if value in (None, "", "N/A") or not isinstance(value, str) and value is not None:
        moment = datetime.now(timezone.utc) if value in (None, "") else None
    else:
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            return value
    return moment.astimezone(GMT7).strftime("%Y-%m-%d %H:%M GMT+7") if moment else str(value)


def now():
    return datetime.now(timezone.utc).isoformat()


SECRETS_DATASET_SLUG = "fongbe-runtime-secrets"
SECRETS_KEYS = ("MINIO_ENDPOINT_URL", "AccessKey", "Secretkey", "BUCKET", "WANDB_API_KEY", "GITHUB_TOKEN")


def resolve_account_key(account=None):
    """Map --account (e.g. '0', 'kaggle_training_token0', or None) to the .env key name."""
    if account is None or str(account).strip() == "":
        return "KAGGLE_API_TOKEN"
    s = str(account).strip()
    if s.isdigit():
        return f"kaggle_training_token{s}"
    return s


def api_client(account=None):
    env_vals = {k.strip(): (v or "").strip() for k, v in dotenv_values(ROOT / ".env").items()}
    account_key = resolve_account_key(account)
    token = env_vals.get(account_key) or os.environ.get(account_key)
    if not token and account is None:
        # Fallback to default Kaggle auth (e.g., ~/.kaggle/kaggle.json or KAGGLE_API_TOKEN)
        load_dotenv(ROOT / ".env")
    elif not token:
        raise RuntimeError(f"Account key {account_key!r} not found or empty in .env")
    else:
        os.environ["KAGGLE_API_TOKEN"] = token
        cfg_dir = Path("/tmp") / f"kaggle_cfg_{re.sub(r'[^a-zA-Z0-9_-]', '_', account_key)}"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KAGGLE_CONFIG_DIR"] = str(cfg_dir)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    username = api.get_config_value("username")
    if not username:
        raise RuntimeError(f"Could not resolve Kaggle username for {account_key!r}")
    return api, account_key, username


def sync_secrets_dataset(account=None, dataset_slug=SECRETS_DATASET_SLUG):
    """Create or update a PRIVATE Kaggle dataset holding MinIO, W&B and GitHub credentials from .env."""
    import tempfile
    api, account_key, username = api_client(account)
    env_vals = {k.strip(): (v or "").strip() for k, v in dotenv_values(ROOT / ".env").items()}
    payload = {}
    for k in SECRETS_KEYS:
        val = env_vals.get(k)
        if not val and k == "BUCKET":
            val = "fongbeasr"
        if val:
            payload[k] = val
    missing = [k for k in ("MINIO_ENDPOINT_URL", "AccessKey", "Secretkey", "WANDB_API_KEY", "GITHUB_TOKEN")
               if k not in payload]
    if missing:
        raise RuntimeError(f".env is missing required secrets for private dataset: {missing}")
    dataset_ref = f"{username}/{dataset_slug}"
    with tempfile.TemporaryDirectory(prefix="fongbe_secrets_") as td:
        tmp = Path(td)
        (tmp / "secrets.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (tmp / "dataset-metadata.json").write_text(json.dumps({
            "title": "Fongbe Runtime Secrets",
            "id": dataset_ref,
            "licenses": [{"name": "unknown"}],
        }, indent=2), encoding="utf-8")
        exists = False
        try:
            st = api.dataset_status(dataset_ref)
            exists = bool(st)
        except Exception:
            exists = False
        if exists:
            api.dataset_create_version(str(tmp), version_notes=f"sync runtime secrets ({gmt7()})", quiet=True)
            action = "updated"
        else:
            api.dataset_create_new(str(tmp), public=False, quiet=True)
            action = "created (private)"
    print(f"Secrets dataset {dataset_ref} {action} via {account_key} (keys: {sorted(payload.keys())})", flush=True)
    return dataset_ref, account_key, username


def cleanup(state_path=None, account=None, kernel=None, secrets_dataset=None,
            delete_secrets=False, delete_kernel=False, force=False):
    """Delete the private runtime secrets dataset and/or Kaggle kernel using the matching account token.

    Safety: refuses to delete a running/queued kernel unless --force is set.
    """
    if not delete_secrets and not delete_kernel:
        raise RuntimeError("Specify --delete-secrets, --delete-kernel, or --all")
    job = None
    if state_path:
        state_path = Path(state_path)
        job = json.loads(state_path.read_text(encoding="utf-8"))
        account = account or job.get("account_env_key")
        kernel = kernel or job.get("kernel")
        secrets_dataset = secrets_dataset or job.get("secrets_dataset")
    api, account_key, username = api_client(account)
    results = {"account_env_key": account_key, "kaggle_username": username, "actions": []}

    if delete_kernel:
        if not kernel:
            raise RuntimeError("No kernel specified (pass --state or --kernel owner/slug)")
        if not force:
            try:
                st = normalized_status(api.kernels_status(kernel).status)
                if st in ("running", "queued"):
                    raise RuntimeError(f"Refusing to delete active kernel {kernel} (status={st}); pass --force to override")
            except RuntimeError:
                raise
            except Exception:
                pass
        api.kernels_delete(kernel, no_confirm=True)
        print(f"Deleted Kaggle kernel: {kernel} (via {account_key})", flush=True)
        results["actions"].append(f"deleted_kernel:{kernel}")
        if job is not None:
            job["kernel_deleted_utc"] = now()
            job["status"] = "cleaned_up" if delete_secrets else "kernel_deleted"

    if delete_secrets:
        ds_ref = secrets_dataset or f"{username}/{SECRETS_DATASET_SLUG}"
        owner_slug, ds_slug = ds_ref.split("/", 1) if "/" in ds_ref else (username, ds_ref)
        api.dataset_delete(owner_slug, ds_slug, no_confirm=True)
        print(f"Deleted private secrets dataset: {owner_slug}/{ds_slug} (via {account_key})", flush=True)
        results["actions"].append(f"deleted_secrets:{owner_slug}/{ds_slug}")
        if job is not None:
            job["secrets_deleted_utc"] = now()
            job["secrets_dataset"] = f"{owner_slug}/{ds_slug} (deleted)"

    if job is not None and state_path is not None:
        atomic_json(state_path, job)
        record_progress(job)
    return results


def note(path, marker, body):
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    section = start + "\n" + body + "\n" + end
    if start in text and end in text:
        text = text.split(start)[0] + section + text.split(end, 1)[1]
    else:
        text += "\n\n" + section + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def record_account_registry(job):
    """Maintain a concise table in docs/PROPOSAL/kaggle_accounts_log.md mapping proposals -> Kaggle accounts."""
    reg_path = ROOT / "docs/PROPOSAL/kaggle_accounts_log.md"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    marker = "row-" + job["slug"]
    acct = job.get("account_env_key") or "default"
    user = job.get("kaggle_username") or job["kernel"].split("/")[0]
    exp = job.get("experiment") or "proposal01"
    row = (f"| `{exp}` | `{job['slug']}` | `{acct}` | `{user}` | "
           f"[kernel]({job['url']}) | `{job['commit'][:8]}` | `{job.get('status', 'submitted')}` | {gmt7()} |")
    if not reg_path.exists():
        header = (
            "# Kaggle Accounts & Proposal Run Registry\n\n"
            "Bảng theo dõi tự động: mỗi thử nghiệm / proposal đang chạy bằng API key của tài khoản Kaggle nào.\n\n"
            "| Proposal / Experiment | Slug | `.env` Account Key | Kaggle Username | Kernel | Commit | Status | Updated |\n"
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
        )
        reg_path.write_text(header, encoding="utf-8", newline="\n")
    text = reg_path.read_text(encoding="utf-8")
    tag = f"<!-- {marker} -->"
    line = f"{row} {tag}"
    lines = text.splitlines()
    replaced = False
    for i, l in enumerate(lines):
        if tag in l:
            lines[i] = line
            replaced = True
            break
    if not replaced:
        lines.append(line)
    reg_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def record_progress(job):
    next_check = job.get("next_check", "N/A")
    # docs/Progress.md is generated by the competition workflow (same file as progress.md on Windows): never write it.
    note(ROOT / "docs/kaggle_runs/jobs.md", "kaggle-" + job["slug"],
         f"## Kaggle job: {job['mode']} ({job.get('experiment', 'proposal01')})\n"
         f"- Updated: {gmt7()}\n- Account key: `{job.get('account_env_key', 'default')}` (username: `{job.get('kaggle_username', job['kernel'].split('/')[0])}`)\n"
         f"- Kernel: {job['kernel']}\n- URL: {job['url']}\n"
         f"- Commit: {job['commit']}\n- Mode: {job['mode']} (smoke is NOT competition training)\n"
         f"- Status: {job.get('status', 'submitted')}\n- Next poll: {gmt7(next_check)}\n"
         f"- Local state: {job['state_path']}\n- Output: {job.get('output_dir', 'not downloaded')}\n"
         f"- Secrets dataset: {job.get('secrets_dataset') or 'none'}\n"
         f"- Details: {job.get('details', '')}\n"
         f"- Latest from log: {json.dumps(job.get('latest', {}), ensure_ascii=False)}\n"
         f"- Resume from: {job.get('resume_from') or 'fresh run'}")
    record_account_registry(job)


def submit(mode, slug, resume_from=None, commit=None, audio_source="hf", experiment=None, gpu_image=False,
           account=None, secrets_dataset=SECRETS_DATASET_SLUG, init_weights_s3=None, pseudo_labels_s3=None,
           accelerator="NvidiaTeslaT4"):
    api, account_key, username = api_client(account)
    if resume_from and not experiment:
        previous = ROOT / ".cache/kaggle" / resume_from.split("/")[-1] / "job.json"
        if previous.exists():
            experiment = json.loads(previous.read_text(encoding="utf-8")).get("experiment")
    experiment = experiment or "proposal01"
    config_path = experiment_config(experiment)
    cfg = load_config(config_path)
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, **NO_WINDOW)
    if dirty.strip():
        raise RuntimeError("Commit/push the intended changes before submitting; working tree is dirty")
    if resume_from and not commit:
        # Exact resume requires the SAME code/config fingerprint as the previous session.
        previous = ROOT / ".cache/kaggle" / resume_from.split("/")[-1] / "job.json"
        if not previous.exists():
            raise RuntimeError(f"No local job record for {resume_from}; pass --commit explicitly")
        commit = json.loads(previous.read_text(encoding="utf-8"))["commit"]
    commit = commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, **NO_WINDOW).strip()
    if mode == "train" and resume_from is None and slug.endswith(("-s2", "-s3", "-s4")):
        raise RuntimeError("Continuation sessions must pass --resume-from <previous kernel>")
    if mode == "infer" and not resume_from and not init_weights_s3:
        raise RuntimeError("infer mode requires --resume-from <owner/slug> or --init-weights-s3")
    if mode == "pseudo_label" and not init_weights_s3 and not resume_from:
        raise RuntimeError("pseudo_label mode requires --init-weights-s3 or --resume-from")
    init_weights_info = None
    pseudo_labels_info = None
    if init_weights_s3:
        from ops.minio_store import presigned_object
        init_weights_info = presigned_object(init_weights_s3)
    if pseudo_labels_s3:
        from ops.minio_store import presigned_object
        pseudo_labels_info = presigned_object(pseudo_labels_s3)
    audio_manifest = None
    if mode == "pseudo_label":
        from ops.minio_store import presigned_archives
        audio_manifest = presigned_archives(["train_uncertain"])
    elif mode == "infer":
        if audio_source == "minio":
            from ops.minio_store import presigned_archives
            audio_manifest = presigned_archives(["test"])
        elif audio_source == "hf":
            from ops.hf_source import REPO, archive_manifest
            revision, archives = archive_manifest(["test"])
            audio_manifest = {"source": f"hf:{REPO}@{revision}", "archives": archives}
    elif mode == "train" and audio_source == "minio":
        # Private mirror: verify completeness locally, then hand Kaggle only presigned GET URLs.
        from ops.minio_store import presigned_archives, client, read_manifest
        mirrored = read_manifest(client())
        expected = [n for n in mirrored.get("expected_archives", []) if n.startswith("audio_train_")]
        absent = [n for n in expected if n not in mirrored["archives"]]
        if not expected or absent:
            raise RuntimeError(f"MinIO mirror incomplete (expected {len(expected)}, missing {absent[:5]})")
        audio_manifest = presigned_archives(["train_reliable", "train_uncertain", "train_religious"])
    elif mode == "train" and audio_source == "hf":
        # Gated HF dataset: token stays local; Kaggle gets ~1 h signed CDN URLs pinned to one commit.
        from ops.hf_source import REPO, archive_manifest
        revision, archives = archive_manifest(["train_reliable", "train_uncertain", "train_religious"])
        if len(archives) != 20:
            raise RuntimeError(f"Expected 20 training archives in {REPO}@{revision}, found {len(archives)}")
        audio_manifest = {"source": f"hf:{REPO}@{revision}", "archives": archives}
    elif mode == "train":
        # Fail locally BEFORE spending GPU quota if the data source is inaccessible.
        from src.download import list_bucket, object_metadata
        base = cfg["download"]["base_url"].rstrip("/") + "/"
        tars = [n for n, _ in list_bucket(base) if n.startswith("audio_train_") and n.endswith(".tar")]
        if not tars:
            raise RuntimeError(f"No training archives reachable at {base}")
        object_metadata(base + tars[0])  # verifies anonymous access + server MD5 availability
    folder = ROOT / ".cache/kaggle" / slug
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / "job.json"
    if state_path.exists():
        old = json.loads(state_path.read_text())
        if old.get("status") not in ("complete", "error", "cancelled", "failed"):
            raise RuntimeError("Existing active job state; inspect it before launching another billed run")
    nb = json.loads((ROOT / "notebook/proposal01_kaggle.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            text = "".join(cell["source"]).replace('GIT_REF = "main"', f'GIT_REF = "{commit}"')
            text = text.replace('EXPERIMENT = "proposal01"', f'EXPERIMENT = "{experiment}"')
            if resume_from:
                text = text.replace('RESUME_CHECKPOINT = ""', 'RESUME_CHECKPOINT = "auto"')
            if audio_manifest:
                text = text.replace('AUDIO_MANIFEST_JSON = ""', f"AUDIO_MANIFEST_JSON = {json.dumps(audio_manifest)!r}")
            if init_weights_info:
                text = text.replace('INIT_WEIGHTS_JSON = ""', f"INIT_WEIGHTS_JSON = {json.dumps(init_weights_info)!r}")
            if pseudo_labels_info:
                text = text.replace('PSEUDO_LABELS_JSON = ""', f"PSEUDO_LABELS_JSON = {json.dumps(pseudo_labels_info)!r}")
            cell["source"] = text.splitlines(keepends=True)
            cell["outputs"], cell["execution_count"] = [], None
    if mode == "diagnose":
        # CPU-only (no GPU quota): clone pinned commit, run 2-rank Gloo determinism/resume diagnosis.
        setup_line = 'subprocess.run(["bash", "bash/setup.sh", CONFIG], cwd=PROJECT, check=True)'
        clone = "".join(nb["cells"][1]["source"])
        if setup_line not in clone:
            raise RuntimeError("Notebook setup line changed; update the diagnose patch")
        clone = clone.replace(
            setup_line,
            'subprocess.run(["python", "-m", "pip", "install", "--quiet", "-r", "requirements.txt"], cwd=PROJECT, check=True)\n'
            'if (PROJECT / "requirements-w2v.txt").exists():\n'
            '    subprocess.run(["python", "-m", "pip", "install", "--quiet", "-r", "requirements-w2v.txt"], cwd=PROJECT, check=True)\n'
            'r = subprocess.run(["python", "-m", "tests.ddp_diagnose"], cwd=PROJECT)\n'
            'if (PROJECT / "tests/w2v_resume_probe.py").exists():\n'
            '    subprocess.run(["python", "-m", "tests.w2v_resume_probe"], cwd=PROJECT)\n'
            '    if (PROJECT / "w2v_resume_probe.json").exists():\n'
            '        import shutil as _sh; _sh.copy(PROJECT / "w2v_resume_probe.json", "/kaggle/working/w2v_resume_probe.json")\n'
            'import shutil\n'
            'if (PROJECT / "ddp_diagnose.json").exists():\n'
            '    shutil.copy(PROJECT / "ddp_diagnose.json", "/kaggle/working/ddp_diagnose.json")\n'
            'r2 = subprocess.run(["python", "-m", "pytest", "-q", "-rs", "-p", "no:warnings", "tests"], cwd=PROJECT)\n'
            'print("diagnose rc", r.returncode, "pytest (all tests incl. Linux Gloo DDP) rc", r2.returncode)\n'
            'assert r.returncode == 0 and r2.returncode == 0, (r.returncode, r2.returncode)\n')
        nb["cells"] = [nb["cells"][0], dict(nb["cells"][1], source=clone.splitlines(keepends=True))]
    if mode == "smoke":
        nb["cells"][2]["source"] = [
            '# Batch-size probe on one T4 (synthetic features): memory + throughput for config choice.\n',
            'subprocess.run(["python", "-m", "src.smoke", "--probe", "4,8,12,16,24",\n',
            '                "--report", "/kaggle/working/gpu_probe.json"], cwd=PROJECT, check=True)\n',
            'import json, torch\n',
            'from datetime import datetime, timezone\n',
            'report = {"mode": "DDP GPU smoke only; no competition training",\n',
            '          "utc": datetime.now(timezone.utc).isoformat(),\n',
            '          "torch": str(torch.__version__),\n',
            '          "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],\n',
            f'          "commit": "{commit}", "setup_tests_and_ddp_capacity": "passed"}}\n',
            'Path("/kaggle/working/ddp_smoke_report.json").write_text(json.dumps(report, indent=2))\n',
            'print(report)\n',
        ]
        nb["cells"][3]["source"] = [
            'print("Smoke job complete. No audio download or competition training attempted.")\n'
        ]
    if mode == "pseudo_label":
        nb["cells"][2]["source"] = [
            "import json as _json, urllib.request as _ur, tarfile as _tf, shutil as _sh\n",
            "from concurrent.futures import ThreadPoolExecutor, as_completed\n",
            "manifest_path = Path('/kaggle/temp/audio_manifest.json')\n",
            f"manifest_path.write_text({json.dumps(audio_manifest)!r})\n",
            "_m = _json.loads(manifest_path.read_text())\n",
            "_root = Path(os.environ['FONGBE_AUDIO_ROOT'])\n",
            "_root.mkdir(parents=True, exist_ok=True)\n",
            "def _extract(_item):\n",
            "    _name, _entry = _item\n",
            "    _n = 0\n",
            "    with _ur.urlopen(_entry['url'], timeout=300) as _resp:\n",
            "        with _tf.open(fileobj=_resp, mode='r|') as _tar:\n",
            "            for _mem in _tar:\n",
            "                if _mem.isfile() and _mem.name.endswith('.wav'):\n",
            "                    _dst = _root / _mem.name\n",
            "                    _dst.parent.mkdir(parents=True, exist_ok=True)\n",
            "                    with _tar.extractfile(_mem) as _s, _dst.open('wb') as _d:\n",
            "                        _sh.copyfileobj(_s, _d, 4*2**20)\n",
            "                    _n += 1\n",
            "    return _name, _n\n",
            "with ThreadPoolExecutor(max_workers=3) as _pool:\n",
            "    for _fut in as_completed([_pool.submit(_extract, it) for it in sorted(_m.items())]):\n",
            "        _nm, _cnt = _fut.result()\n",
            "        print(f'Extracted uncertain archive: {_nm} ({_cnt} wavs)', flush=True)\n",
        ]
        nb["cells"][3]["source"] = [
            "import glob\n",
            "CKPT = os.environ.get('FONGBE_INIT_WEIGHTS')\n",
            "if not CKPT:\n",
            "    found = sorted(glob.glob('/kaggle/input/**/best/model.pt', recursive=True))\n",
            "    assert len(found) == 1, f'Expected 1 best/model.pt, found {found}'\n",
            "    CKPT = found[0]\n",
            "print('Pseudo-labeling with checkpoint:', CKPT, flush=True)\n",
            "subprocess.run([\n",
            "    'python', '-m', 'src.pseudo_label',\n",
            "    '--checkpoint', CKPT,\n",
            "    '--csv', 'data/splits/all_labels_valspk_jdg_v1/train.csv',\n",
            "    '--root', os.environ['FONGBE_AUDIO_ROOT'],\n",
            "    '--output', '/kaggle/working/pseudo_labels_uncertain.csv',\n",
            "    '--source', 'uncertain', '--max-duration', '20.0', '--batch-size', '16', '--num-workers', '2'\n",
            "], cwd=PROJECT, check=True)\n",
            "print('Pseudo-labeling complete! Output: /kaggle/working/pseudo_labels_uncertain.csv')\n",
        ]
    if mode == "infer":
        # Download test audio only, locate best/model.pt from attached kernel_sources, run GPU inference.
        dl_src = "".join(nb["cells"][2]["source"]).replace('"--config", CONFIG', '"--config", CONFIG, "--include-test"')
        nb["cells"][2]["source"] = [
            "import glob\n",
            "found_best = sorted(glob.glob('/kaggle/input/**/best/model.pt', recursive=True))\n",
            "assert len(found_best) == 1, f'Expected 1 best/model.pt in /kaggle/input, found: {found_best}'\n",
            "BEST_CKPT = found_best[0]\n",
            "print('Using checkpoint:', BEST_CKPT)\n",
        ] + dl_src.splitlines(keepends=True)
        # Override fetch_audio call to only download test archives (avoid downloading 17-40 GB train audio)
        nb["cells"][2]["source"] = [
            "import glob\n",
            "BEST_CKPT = os.environ.get('FONGBE_INIT_WEIGHTS')\n",
            "if not BEST_CKPT:\n",
            "    found_best = sorted(glob.glob('/kaggle/input/**/best/model.pt', recursive=True))\n",
            "    assert len(found_best) == 1, f'Expected 1 best/model.pt in /kaggle/input, found: {found_best}'\n",
            "    BEST_CKPT = found_best[0]\n",
            "print('Using checkpoint:', BEST_CKPT)\n",
            "manifest_path = Path('/kaggle/temp/audio_manifest.json')\n",
            f"manifest_path.write_text({json.dumps(audio_manifest)!r})\n",
            "subprocess.run(['git', '-C', str(PROJECT), 'fetch', '-q', 'origin', 'main'], check=True)\n",
            "fetcher = Path('/kaggle/temp/fetch_audio.py')\n",
            "fetcher.write_bytes(subprocess.check_output(['git', '-C', str(PROJECT), 'show', 'FETCH_HEAD:ops/fetch_audio.py']))\n",
            "import json as _json, hashlib as _hl, urllib.request as _ur, tarfile as _tf, shutil as _sh, base64 as _b64\n",
            "_m = _json.loads(manifest_path.read_text())\n",
            "_root = Path(os.environ['FONGBE_AUDIO_ROOT'])\n",
            "_root.mkdir(parents=True, exist_ok=True)\n",
            "for _name, _entry in sorted(_m.items()):\n",
            "    with _ur.urlopen(_entry['url'], timeout=300) as _resp:\n",
            "        with _tf.open(fileobj=_resp, mode='r|') as _tar:\n",
            "            for _mem in _tar:\n",
            "                if _mem.isfile() and _mem.name.endswith('.wav'):\n",
            "                    _dst = _root / _mem.name\n",
            "                    _dst.parent.mkdir(parents=True, exist_ok=True)\n",
            "                    with _tar.extractfile(_mem) as _s, _dst.open('wb') as _d:\n",
            "                        _sh.copyfileobj(_s, _d, 4*2**20)\n",
            "    print('Extracted test archive:', _name, flush=True)\n",
        ]
        nb["cells"][3]["source"] = [
            "subprocess.run([\n",
            "    'python', '-m', 'src.infer',\n",
            "    '--checkpoint', BEST_CKPT,\n",
            "    '--csv', 'data/Test.csv',\n",
            "    '--root', os.environ['FONGBE_AUDIO_ROOT'],\n",
            "    '--output', '/kaggle/working/submission.csv',\n",
            "    '--device', 'cuda', '--threads', '4', '--syllabify'\n",
            "], cwd=PROJECT, check=True)\n",
            "print('Inference complete! Output: /kaggle/working/submission.csv')\n",
        ]
    notebook_path = folder / "notebook.ipynb"
    atomic_json(notebook_path, nb)
    dataset_sources = []
    attached_secrets = None
    if secrets_dataset:
        attached_secrets, _, _ = sync_secrets_dataset(account=account_key, dataset_slug=secrets_dataset)
        dataset_sources.append(attached_secrets)
    kernel = f"{username}/{slug}"
    atomic_json(folder / "kernel-metadata.json", {
        "id": kernel, "title": slug.replace("-", " "), "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        # diagnose --gpu-image: CPU tests on the GPU image (its torch build differs from the CPU image's).
        "enable_gpu": mode != "diagnose" or gpu_image,
        "machine_shape": None if mode == "diagnose" and not gpu_image else accelerator,
        "enable_internet": True,
        "dataset_sources": dataset_sources, "competition_sources": [],
        "kernel_sources": [resume_from] if resume_from else [], "model_sources": [],
    })
    response = api.kernels_push(str(folder), acc=None if mode == "diagnose" and not gpu_image else accelerator,
                                timeout="43200" if mode in ("train", "pseudo_label") else "3600")
    errors = getattr(response, "error", None)
    if errors:
        raise RuntimeError(str(errors))
    job = {"kernel": kernel, "url": f"https://www.kaggle.com/code/{kernel}", "slug": slug,
           "mode": mode, "commit": commit, "submitted_utc": now(), "status": "submitted",
           "state_path": str(state_path), "notebook_sha256": sha256(notebook_path),
           "version": getattr(response, "version_number", None), "resume_from": resume_from,
           "audio_source": audio_source, "experiment": experiment, "config": config_path,
           "account_env_key": account_key, "kaggle_username": username,
           "secrets_dataset": attached_secrets}
    atomic_json(state_path, job)
    record_progress(job)
    print(json.dumps(job, indent=2))
    return state_path


def stream_log(api, kernel, budget=45):
    import threading
    chunks = []

    def reader():
        try:
            for event in api.kernels_logs_stream(kernel):
                chunks.append(event.get("data", ""))
        except Exception as exc:
            chunks.append(f"\n[log stream error {type(exc).__name__}]")
    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    thread.join(budget)
    return "".join(chunks)


def summarize_log(raw):
    """Latest progress lines from the Kaggle log (JSON stream or plain text)."""
    try:
        text = "".join(r.get("data", "") for r in json.loads(raw))
    except (ValueError, TypeError, AttributeError):
        text = raw
    out = {}
    patterns = {"train": r"step=(\d+) epoch=([\d.]+) loss=([\d.]+) lr=([\d.]+)",
                "validation": r"Validation step=(\d+) general=([\d.]+) religious=([\d.]+) all=([\d.]+)",
                "download": r"(OK audio_\S+: .*|Ready: .*|Need ~.*)"}
    for key, pattern in patterns.items():
        found = re.findall(pattern, text)
        if found:
            out[key] = found[-1] if isinstance(found[-1], str) else " ".join(found[-1])
            out[key + "_count"] = len(found)
    errors = re.findall(r"(\w+Error: .*)", text)
    if errors:
        out["last_error"] = errors[-1][:300]
    return out


def normalized_status(value):
    s = str(value).lower().split(".")[-1]
    return "complete" if s in ("completed", "complete") else s


def poll(state_path):
    state_path = Path(state_path)
    job = json.loads(state_path.read_text(encoding="utf-8"))
    api, _, _ = api_client(job.get("account_env_key"))
    response = api.kernels_status(job["kernel"])
    job["status"] = normalized_status(response.status)
    job["checked_utc"] = now()
    job["details"] = getattr(response, "failure_message", None) or ""
    # Logs are text from our own notebook. Never put tokens in notebook code/output.
    try:
        # Finished sessions expose the full log; running ones only via the SSE stream (time-boxed).
        log = api.kernels_logs(job["kernel"]) or stream_log(api, job["kernel"])
        (state_path.parent / "remote.log").write_text(log, encoding="utf-8", newline="\n")
        job["latest"] = summarize_log(log)
    except Exception as exc:
        job["log_fetch_error"] = type(exc).__name__
    terminal = job["status"] in ("complete", "error", "cancelled", "failed")
    if terminal and not job.get("downloaded"):
        destination = ROOT / "docs/kaggle_runs" / job["slug"] / job["commit"][:12]
        # Skip resume checkpoints (~0.5 GB): continuation sessions read them on Kaggle directly.
        api.kernels_output(job["kernel"], str(destination), file_pattern=r"^(?!.*checkpoints/)",
                           force=True, quiet=True)
        job.update(downloaded=True, output_dir=str(destination), next_check="N/A")
        metrics = list(destination.rglob("metrics.json"))
        summaries = []
        for path in metrics:
            try:
                summaries.append({"path": str(path), "metrics": json.loads(path.read_text(encoding="utf-8"))})
            except (ValueError, OSError):
                pass
        atomic_json(destination / "collected_summary.json", {
            "job": job, "metrics": summaries,
            "note": "Smoke outputs are software diagnostics, not Fongbe accuracy.",
        })
        note(ROOT / "docs/results.md", "kaggle-" + job["slug"],
             f"## Kaggle {job['mode']}: {job['kernel']}\n"
             f"- Time: {gmt7()}\n- Commit: {job['commit']}\n- Status: {job['status']}\n"
             f"- Config: {job.get('config', CONFIG)}; run hyperparameters are in resolved_config.yaml for training jobs.\n"
             f"- Local outputs: {destination}\n- Details: {job['details']}\n"
             f"- {'No competition WER: this was a GPU software smoke test.' if job['mode']=='smoke' else 'See collected_summary.json and downloaded run manifest/logs.'}")
    atomic_json(state_path, job)
    record_progress(job)
    print(f"{gmt7(job['checked_utc'])} {job['kernel']}: {job['status']}", flush=True)
    return terminal


def _session_text(job):
    parts = []
    for path in [Path(job["state_path"]).parent / "remote.log", *Path(job["output_dir"]).glob("*.log"),
                 *Path(job["output_dir"]).rglob("console.log")]:
        try:
            parts.append(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    return "\n".join(parts)


def next_session(job):
    """Chain a continuation when the session paused cleanly, or after an infrastructure failure
    (OOM kill, hang) that happened AFTER this session saved a checkpoint. Never after divergence."""
    if job.get("mode") != "train" or job.get("status") not in ("complete", "error"):
        return None, f"not chaining: mode={job.get('mode')} status={job.get('status')}"
    if job["status"] == "complete":
        statuses = list(Path(job["output_dir"]).rglob("status.json"))
        if len(statuses) != 1:
            return None, f"not chaining: found {len(statuses)} status.json in output"
        run_status = json.loads(statuses[0].read_text(encoding="utf-8"))
        if run_status.get("status") != "paused":
            return None, f"not chaining: training status={run_status.get('status')}"
        step = run_status.get("step")
    else:
        text = _session_text(job)
        if "Training diverged" in text or "FloatingPointError" in text or "DDP replicas diverged" in text:
            return None, "not chaining: numerical divergence needs human review"
        consoles = list(Path(job["output_dir"]).rglob("console.log"))
        saved = re.findall(r"Saved step=(\d+) checkpoint", "".join(
            c.read_text(encoding="utf-8", errors="ignore") for c in consoles))
        if not saved:
            return None, "not chaining: failed session saved no checkpoint"
        step = saved[-1]
    match = re.fullmatch(r"(.*-s)(\d+)", job["slug"])
    if not match:
        return None, "not chaining: slug lacks -sN suffix"
    slug = f"{match.group(1)}{int(match.group(2)) + 1}"
    return (submit("train", slug, resume_from=job["kernel"], audio_source=job.get("audio_source", "hf"),
                   experiment=job.get("experiment"), account=job.get("account_env_key"),
                   secrets_dataset=job.get("secrets_dataset").split("/")[-1] if job.get("secrets_dataset") else None),
            f"chained {slug} from step {step} (previous status {job['status']})")


def watch(state_path, interval, max_hours, chain_sessions=0):
    end = time.monotonic() + max_hours*3600
    path = Path(state_path)
    if not path.is_absolute():
        path = ROOT / path
    if WINDOWLESS:  # scheduled task: switch the bootstrap log to the job's watcher.log
        sys.stdout = sys.stderr = open(path.parent / "watcher.log", "a", encoding="utf-8", buffering=1)
    while time.monotonic() < end:
        try:
            if poll(path):
                if chain_sessions > 0:
                    job = json.loads(path.read_text(encoding="utf-8"))
                    new_state, message = next_session(job)
                    print(f"{gmt7()} {message}", flush=True)
                    if new_state is not None:
                        path, chain_sessions = Path(new_state), chain_sessions - 1
                        end = time.monotonic() + max_hours*3600
                        continue
                return
        except Exception as exc:
            # Do not log credentials/HTTP headers.
            print(f"{gmt7()} polling error: {type(exc).__name__}", flush=True)
        job = json.loads(path.read_text(encoding="utf-8"))
        job["next_check"] = (datetime.now(timezone.utc)+timedelta(seconds=interval)).isoformat()
        job["watcher_pid"] = os.getpid()
        atomic_json(path, job)
        record_progress(job)
        time.sleep(interval)
    job = json.loads(path.read_text(encoding="utf-8"))
    job["details"] = "Watcher deadline reached; poll manually. Job was NOT cancelled."
    job["next_check"] = "manual check required"
    atomic_json(path, job)
    record_progress(job)


def detach(state_path, interval, chain_sessions=0):
    path = Path(state_path).resolve()
    log = open(path.parent / "watcher.log", "ab", buffering=0)
    kwargs = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen([sys.executable, "-u", "-m", "ops.kaggle_run", "watch",
                             "--state", str(path), "--interval", str(interval),
                             "--chain-sessions", str(chain_sessions)],
                            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                            env=dict(os.environ, PYTHONUTF8="1"), **kwargs)
    log.close()
    job = json.loads(path.read_text(encoding="utf-8"))
    job.update(watcher_pid=proc.pid, next_check=now())
    atomic_json(path, job)
    record_progress(job)
    print(f"Started local watcher PID={proc.pid}, every {interval}s, chaining up to {chain_sessions} "
          "continuation session(s). Requires this PC to remain running.")


def schedule(state_path, interval, chain_sessions):
    """Windows: run the watcher as a Task Scheduler task (survives the launching shell).
    Runs while the user is logged on and the PC is awake."""
    if os.name != "nt":
        raise RuntimeError("schedule is Windows-only; use detach on POSIX")
    rel = Path(state_path)
    rel = rel.resolve().relative_to(ROOT) if rel.is_absolute() else rel
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    command = (f'"{pythonw}" "{ROOT / "ops" / "kaggle_run.py"}" watch --state {rel.as_posix()} '
               f"--interval {interval} --chain-sessions {chain_sessions}")
    if len(command) > 230:  # schtasks silently truncates long /TR commands (observed ~250)
        raise RuntimeError(f"Task command too long for schtasks ({len(command)} chars)")
    subprocess.run(["schtasks", "/Create", "/TN", TASK_NAME, "/TR", command, "/SC", "ONCE",
                    "/ST", "23:59", "/F"], check=True, capture_output=True, text=True)
    subprocess.run(["schtasks", "/Run", "/TN", TASK_NAME], check=True, capture_output=True, text=True)
    print(f"Scheduled task {TASK_NAME} started: {command}")


WINDOWLESS = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["submit", "poll", "watch", "detach", "schedule", "sync-secrets", "accounts", "cleanup"])
    p.add_argument("--mode", choices=["smoke", "diagnose", "train", "infer", "pseudo_label"], default="smoke")
    p.add_argument("--slug", default="fongbe-p01-2t4-smoke")
    p.add_argument("--state")
    p.add_argument("--interval", type=int, default=120)
    p.add_argument("--resume-from", help="previous training kernel owner/slug whose Output holds last.pt")
    p.add_argument("--commit", help="override pinned commit (default: HEAD, or the resumed job's commit)")
    p.add_argument("--audio-source", choices=["hf", "minio", "gcs"], default="minio",
                   help="train: private MinIO mirror (default), gated HF dataset, or legacy GCS bucket")
    p.add_argument("--chain-sessions", type=int, default=0,
                   help="watch/detach: auto-submit up to N continuation sessions while training is 'paused'")
    p.add_argument("--max-hours", type=float, default=24)
    p.add_argument("--gpu-image", action="store_true", help="diagnose on the T4 image (same torch as training)")
    p.add_argument("--experiment", help="bash/experiments/<name>.sh (default proposal01, or the resumed job's)")
    p.add_argument("--account", help=".env Kaggle token key or index (e.g. 0..7 or kaggle_training_token0)")
    p.add_argument("--secrets-dataset", default=SECRETS_DATASET_SLUG,
                   help="private Kaggle dataset slug for MinIO/W&B/GitHub secrets (empty to disable)")
    p.add_argument("--no-secrets-dataset", action="store_true", help="do not sync/attach private secrets dataset")
    p.add_argument("--kernel", help="cleanup: Kaggle kernel ref owner/slug (optional when --state is given)")
    p.add_argument("--delete-secrets", action="store_true", help="cleanup: delete the private secrets dataset")
    p.add_argument("--delete-kernel", action="store_true", help="cleanup: delete the Kaggle notebook/kernel")
    p.add_argument("--all", dest="delete_all", action="store_true", help="cleanup: delete both secrets dataset and kernel")
    p.add_argument("--init-weights-s3", help="MinIO S3 key for warm-start / teacher model.pt (e.g. models/p04_a1_swa.pt)")
    p.add_argument("--pseudo-labels-s3", help="MinIO S3 key for pseudo_labels CSV overlay")
    p.add_argument("--accelerator", default="NvidiaTeslaT4", choices=["NvidiaTeslaT4", "NvidiaTeslaP100"],
                   help="Kaggle GPU machine_shape (default NvidiaTeslaT4; use NvidiaTeslaP100 for 1-GPU jobs)")
    p.add_argument("--force", action="store_true", help="cleanup: allow deleting a running/queued kernel")
    a = p.parse_args()
    secrets_slug = None if a.no_secrets_dataset or not a.secrets_dataset else a.secrets_dataset
    if a.action == "accounts":
        env_vals = {k.strip(): (v or "").strip() for k, v in dotenv_values(ROOT / ".env").items()}
        keys = sorted(k for k in env_vals if k.startswith("kaggle_training_token") and env_vals[k])
        for k in keys:
            _, _, uname = api_client(k)
            print(f"{k} -> {uname}")
    elif a.action == "sync-secrets":
        sync_secrets_dataset(account=a.account, dataset_slug=secrets_slug or SECRETS_DATASET_SLUG)
    elif a.action == "cleanup":
        cleanup(state_path=a.state, account=a.account, kernel=a.kernel,
                secrets_dataset=None if a.state and a.secrets_dataset == SECRETS_DATASET_SLUG else a.secrets_dataset,
                delete_secrets=a.delete_secrets or a.delete_all,
                delete_kernel=a.delete_kernel or a.delete_all,
                force=a.force)
    elif a.action == "submit":
        submit(a.mode, a.slug, a.resume_from, a.commit, a.audio_source, a.experiment, a.gpu_image,
               account=a.account, secrets_dataset=secrets_slug,
               init_weights_s3=a.init_weights_s3, pseudo_labels_s3=a.pseudo_labels_s3,
               accelerator=a.accelerator)
    elif not a.state:
        p.error("--state is required")
    elif a.action == "poll":
        poll(a.state)
    elif a.action == "detach":
        detach(a.state, a.interval, a.chain_sessions)
    elif a.action == "schedule":
        schedule(a.state, a.interval, a.chain_sessions)
    else:
        watch(a.state, a.interval, a.max_hours, a.chain_sessions)


if __name__ == "__main__":
    if sys.stdout is None or sys.stderr is None:  # pythonw (Task Scheduler): capture everything
        WINDOWLESS = True
        (ROOT / ".cache").mkdir(exist_ok=True)
        sys.stdout = sys.stderr = open(ROOT / ".cache" / "watcher_task.log", "a", encoding="utf-8", buffering=1)
        print(f"{now()} watcher task start: {sys.argv[1:]}", flush=True)
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
