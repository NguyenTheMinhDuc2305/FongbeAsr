"""Mirror competition audio archives into the private MinIO bucket and issue presigned URLs.

Credentials stay LOCAL (.env: MINIO_ENDPOINT_URL, AccessKey, Secretkey, BUCKET). Kaggle only ever
receives short-lived, read-only presigned GET URLs for individual archives.

    python -m ops.minio_store status
    python -m ops.minio_store mirror --source https://storage.googleapis.com/fongbe/
    python -m ops.minio_store wait-and-mirror --source https://storage.googleapis.com/fongbe/ --interval 1800

The bucket must stay private: the data is "confidential, for use in this challenge only".
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

if not __package__:  # allow execution as a script (Task Scheduler)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import dotenv_values
from src.common import ROOT

PREFIX = "competition/v1/"  # object layout: <PREFIX>audio_*.tar, <PREFIX>manifest.json
MANIFEST = PREFIX + "manifest.json"
PART = 64 * 2**20
TASK = "FongbeHfMirror"  # Windows scheduled task: wait for HF access -> mirror -> train from MinIO


def settings():
    cfg = {k.strip(): (v or "").strip() for k, v in dotenv_values(ROOT / ".env").items()}
    missing = [k for k in ("MINIO_ENDPOINT_URL", "AccessKey", "Secretkey") if not cfg.get(k)]
    if missing:
        raise RuntimeError(f".env is missing {missing}")
    # S3 bucket names must be lowercase; default to 'fongbeasr' if BUCKET is not explicitly set.
    bucket_name = (cfg.get("BUCKET") or "fongbeasr").lower()
    return cfg["MINIO_ENDPOINT_URL"], cfg["AccessKey"], cfg["Secretkey"], bucket_name


def client():
    import boto3
    from botocore.config import Config
    endpoint, key, secret, _ = settings()
    return boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=key, aws_secret_access_key=secret,
                        region_name="us-east-1",
                        config=Config(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"},
                                      connect_timeout=20, read_timeout=300))


def bucket():
    return settings()[3]


class HashingReader(io.RawIOBase):
    """Read-only stream wrapper computing MD5 + SHA256 + byte count as boto3 consumes it."""

    def __init__(self, stream):
        self.stream, self.md5, self.sha256, self.bytes = stream, hashlib.md5(), hashlib.sha256(), 0

    def readable(self):
        return True

    def read(self, size=-1):
        data = self.stream.read(size if size and size > 0 else PART)
        self.md5.update(data)
        self.sha256.update(data)
        self.bytes += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


class GcsHttpSource:
    """The organizers' public GCS bucket (XML API). Raises PermissionError on 401/403."""

    def __init__(self, base_url):
        self.base = base_url.rstrip("/") + "/"

    def archives(self):
        from src.download import list_bucket
        try:
            return sorted(n for n, _ in list_bucket(self.base) if n.startswith("audio_") and n.endswith(".tar"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise PermissionError(f"Source {self.base} denies anonymous access (HTTP {exc.code})") from exc
            raise

    def metadata(self, name):
        from src.download import object_metadata
        return object_metadata(self.base + name)  # size, md5 (base64), generation

    def open(self, name, meta):
        pinned = self.base + name + (f"?generation={meta['generation']}" if meta.get("generation") else "")
        return urllib.request.urlopen(pinned, timeout=300)


class HfSource:
    """Gated HF dataset via locally-signed CDN URLs (token never leaves this machine)."""

    def __init__(self, revision="main"):
        from ops.hf_source import REPO, repo_info, sha256sums
        self.revision, self.files = repo_info(revision)
        self.sums = sha256sums(self.revision)
        self.base = f"hf:{REPO}@{self.revision}"

    def archives(self):
        return sorted(n for n in self.files if n.startswith("audio_") and n.endswith(".tar"))

    def metadata(self, name):
        return {"size": self.files[name]["size"], "sha256": self.sums.get(name) or self.files[name]["sha256"],
                "generation": self.revision}

    def open(self, name, meta):
        from ops.hf_source import signed_url
        url, _ = signed_url(self.revision, name, meta["size"])  # fresh ~1 h link per archive
        return urllib.request.urlopen(url, timeout=300)


class LocalDirSource:
    """Archives already on disk (e.g. a manual download); also used by the self-test."""

    def __init__(self, directory):
        self.dir = Path(directory)

    def archives(self):
        return sorted(p.name for p in self.dir.glob("audio_*.tar"))

    def metadata(self, name):
        md5 = hashlib.md5()
        with (self.dir / name).open("rb") as f:
            for block in iter(lambda: f.read(PART), b""):
                md5.update(block)
        return {"size": (self.dir / name).stat().st_size, "md5": base64.b64encode(md5.digest()).decode(),
                "generation": None}

    def open(self, name, meta):
        return (self.dir / name).open("rb")


def read_manifest(s3, prefix=PREFIX):
    try:
        return json.loads(s3.get_object(Bucket=bucket(), Key=prefix + "manifest.json")["Body"].read())
    except s3.exceptions.NoSuchKey:
        return {"archives": {}}


def _mirror_one(s3, source, name, meta, prefix, retries=4):
    """Stream one archive source -> MinIO multipart, verifying the source checksum. Retries transient
    failures with a fresh source stream (fresh signed URL for HF); deletes any unverified object."""
    from boto3.s3.transfer import TransferConfig
    key = "md5" if meta.get("md5") else "sha256"
    for attempt in range(1, retries + 1):
        start = time.monotonic()
        try:
            with source.open(name, meta) as stream:
                reader = HashingReader(stream)
                s3.upload_fileobj(reader, bucket(), prefix + name,
                                  ExtraArgs={"Metadata": {f"source-{key}": meta[key],
                                                          "source-generation": str(meta.get("generation"))}},
                                  Config=TransferConfig(multipart_chunksize=PART, max_concurrency=4))
            md5, sha = base64.b64encode(reader.md5.digest()).decode(), reader.sha256.hexdigest()
            digest = md5 if key == "md5" else sha
            if reader.bytes != meta["size"] or digest != meta[key]:
                raise IOError(f"integrity mismatch ({reader.bytes}/{meta['size']} B, {key} {digest} != {meta[key]})")
            seconds = time.monotonic() - start
            return {**meta, "md5": md5, "sha256": sha, "seconds": round(seconds, 1),
                    "mirrored_utc": datetime.now(timezone.utc).isoformat()}
        except Exception as exc:  # network, S3, integrity: never keep an unverified object
            try:
                s3.delete_object(Bucket=bucket(), Key=prefix + name)
            except Exception:
                pass
            if attempt == retries or isinstance(exc, PermissionError):
                raise
            print(f"retry {attempt}/{retries} {name}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            time.sleep(15 * attempt)


def mirror(source, prefix=PREFIX, only=None, parallel=3):
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    s3, name_bucket = client(), bucket()
    manifest = read_manifest(s3, prefix)
    names = source.archives() if only is None else only
    if only is None:  # the full source listing defines completeness for pre-submission checks
        manifest["expected_archives"] = names
    manifest["source"] = getattr(source, "base", str(getattr(source, "dir", "")))
    names = sorted(names, key=lambda n: (not n.startswith("audio_train_"), n))  # training data first
    todo = []
    for name in names:
        meta = source.metadata(name)
        have = manifest["archives"].get(name)
        key = "md5" if meta.get("md5") else "sha256"
        if have and have.get(key) == meta[key] and have["size"] == meta["size"]:
            try:
                if s3.head_object(Bucket=name_bucket, Key=prefix + name)["ContentLength"] == meta["size"]:
                    print(f"skip {name} (already mirrored, checksum match)", flush=True)
                    continue
            except s3.exceptions.ClientError:
                pass
        todo.append((name, meta))
    total = sum(m["size"] for _, m in todo)
    print(f"{len(names)} source archives; mirroring {len(todo)} ({total/1e9:.1f} GB) -> s3://{name_bucket}/{prefix} "
          f"with {parallel} parallel streams", flush=True)
    lock, start, done_bytes = threading.Lock(), time.monotonic(), 0

    def save():
        s3.put_object(Bucket=name_bucket, Key=prefix + "manifest.json",
                      Body=json.dumps(manifest, indent=2).encode(), ContentType="application/json")
    save()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = {pool.submit(_mirror_one, s3, source, name, meta, prefix): name for name, meta in todo}
        for future in as_completed(futures):
            name = futures[future]
            entry = future.result()  # re-raises after retries: stop rather than leave silent gaps
            with lock:
                manifest["archives"][name] = entry
                save()
                done_bytes += entry["size"]
                rate = done_bytes / 1e6 / max(time.monotonic() - start, 1e-9)
                left = (total - done_bytes) / 1e6 / max(rate, 1e-9) / 3600
            print(f"OK {name}: {entry['size']/1e9:.2f} GB in {entry['seconds']:.0f} s; overall {rate:.1f} MB/s, "
                  f"{done_bytes/1e9:.1f}/{total/1e9:.1f} GB, ~{left:.1f} h left", flush=True)
    save()
    return manifest


def presigned_archives(groups, expires=24 * 3600, prefix=PREFIX):
    """{archive: {url, size, md5}} for archives whose name matches audio_<group>_*.tar."""
    s3 = client()
    manifest = read_manifest(s3, prefix)["archives"]
    chosen = {n: m for n, m in manifest.items() if any(n.startswith(f"audio_{g}_") for g in groups)}
    for group in groups:
        if not any(n.startswith(f"audio_{group}_") for n in chosen):
            raise RuntimeError(f"No mirrored archives for group '{group}' in s3://{bucket()}/{prefix}")
    return {n: {"url": s3.generate_presigned_url("get_object", Params={"Bucket": bucket(), "Key": prefix + n},
                                                 ExpiresIn=expires),
                "size": m["size"], "md5": m["md5"]} for n, m in sorted(chosen.items())}


def upload_object(local_path, s3_key):
    """Upload a local artifact (checkpoint, CSV, LM) to MinIO and return its s3_key, size, sha256."""
    local_path = Path(local_path)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    s3 = client()
    bkt = bucket()
    size = local_path.stat().st_size
    t0 = time.monotonic()
    s3.upload_file(str(local_path), bkt, s3_key)
    elapsed = time.monotonic() - t0
    print(f"Uploaded {local_path} -> s3://{bkt}/{s3_key} ({size/1e6:.1f} MB in {elapsed:.1f}s)", flush=True)
    return {"bucket": bkt, "key": s3_key, "size": size}


def presigned_object(s3_key, expires=24 * 3600):
    """Verify object exists in MinIO and return {key, size, url}."""
    s3 = client()
    bkt = bucket()
    head = s3.head_object(Bucket=bkt, Key=s3_key)
    url = s3.generate_presigned_url("get_object", Params={"Bucket": bkt, "Key": s3_key}, ExpiresIn=expires)
    return {"key": s3_key, "size": int(head["ContentLength"]), "url": url}


def status(prefix=PREFIX):
    s3 = client()
    manifest = read_manifest(s3, prefix)["archives"]
    total = sum(m["size"] for m in manifest.values())
    print(f"s3://{bucket()}/{prefix}: {len(manifest)} archives mirrored, {total/1e9:.2f} GB")
    for name, meta in sorted(manifest.items()):
        print(f"  {name}  {meta['size']/1e9:.3f} GB  md5={meta['md5']}")
    return manifest


def wait_and_mirror(source_url, interval, max_hours, train_slug=None, resume_from=None, chain_sessions=2):
    """Poll the organizers' source; when readable, mirror everything, then optionally resume training
    from the private mirror and keep watching it (all from this one local process)."""
    from ops.kaggle_run import gmt7, submit, watch
    deadline = time.monotonic() + max_hours * 3600
    while time.monotonic() < deadline:
        try:
            source = HfSource() if source_url == "hf" else GcsHttpSource(source_url)
            source.archives()
        except PermissionError as exc:
            print(f"{gmt7()} source still closed: {exc}", flush=True)
            time.sleep(interval)
            continue
        except OSError as exc:  # transient network issue
            print(f"{gmt7()} source check failed ({type(exc).__name__}); retrying", flush=True)
            time.sleep(interval)
            continue
        mirror(source)
        print(f"{gmt7()} Mirror complete.", flush=True)
        if train_slug:
            state = submit("train", train_slug, resume_from=resume_from, audio_source="minio")
            print(f"{gmt7()} submitted {train_slug} (resume from {resume_from}) using the MinIO mirror", flush=True)
            watch(state, 600, 24, chain_sessions)
        return True
    print(f"{gmt7()} Gave up waiting for the source.", flush=True)
    return False


def schedule(args):
    """Windows Task Scheduler wrapper (survives the launching shell); pythonw logs to .cache/minio_mirror.log."""
    import subprocess
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    command = f'"{pythonw}" "{ROOT / "ops" / "minio_store.py"}" {args}'
    if len(command) > 230:  # schtasks silently truncates long /TR commands (observed ~250)
        raise RuntimeError(f"Task command too long for schtasks ({len(command)} chars)")
    subprocess.run(["schtasks", "/Create", "/TN", TASK, "/TR", command, "/SC", "ONCE",
                    "/ST", "23:59", "/F"], check=True, capture_output=True, text=True)
    subprocess.run(["schtasks", "/Run", "/TN", TASK], check=True, capture_output=True, text=True)
    print(f"Scheduled task {TASK} started ({len(command)} chars): {command}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["status", "mirror", "wait-and-mirror", "schedule"])
    p.add_argument("--source", default="hf",
                   help="'hf' (gated HF dataset), a bucket URL, or a local directory with audio_*.tar")
    p.add_argument("--interval", type=int, default=1800)
    p.add_argument("--max-hours", type=float, default=72)
    p.add_argument("--train-slug", help="after mirroring, submit this training session from the mirror")
    p.add_argument("--resume-from", help="previous training kernel to resume (with --train-slug)")
    p.add_argument("--chain-sessions", type=int, default=2)
    p.add_argument("--task-args", help="schedule: arguments for the scheduled wait-and-mirror run")
    a = p.parse_args()
    if a.action == "status":
        status()
    elif a.action == "mirror":
        src = (LocalDirSource(a.source) if Path(a.source).is_dir() else
               HfSource() if a.source == "hf" else GcsHttpSource(a.source))
        mirror(src)
    elif a.action == "schedule":
        schedule(a.task_args)
    else:
        wait_and_mirror(a.source, a.interval, a.max_hours, a.train_slug, a.resume_from, a.chain_sessions)


if __name__ == "__main__":
    if sys.stdout is None or sys.stderr is None:  # pythonw / Task Scheduler
        (ROOT / ".cache").mkdir(exist_ok=True)
        sys.stdout = sys.stderr = open(ROOT / ".cache" / "minio_mirror.log", "a", encoding="utf-8", buffering=1)
    main()
