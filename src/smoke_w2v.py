"""proposal04 mandatory GPU smoke on real audio (Kaggle 2xT4), before the long runs.

Run A: smoke config (= A2 recipe and schedule), 100 updates with per-step logs; the 8 most memory-hungry
       steps of the epoch go first (worst case for OOM); full-size DDP FP16; one full validation at the end.
Run B: resume from A's step-80 file, stop at step 90 -> compare per-step loss and batch sizes on 81..90.
Gates (exit 1 if any fails): no crash/OOM, finite + decreasing loss, resume equality, pretrained weights loaded.
Throughput is projected onto the A2 schedule and reported (> 30 h is a WARNING to cut epochs, not data).

    python -m src.smoke_w2v --config data/configs/training/proposal04_smoke.yaml \
        --target data/configs/training/proposal04_a2.yaml --report /kaggle/working/outputs/p04_smoke/smoke_report.json
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from src.common import atomic_json, load_config, project_path, read_csv
from src.train import filter_rows

TORCHRUN = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--max_restarts=0"]


def records(path):
    p = Path(path)
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()] if p.exists() else []


def launch(config, nproc, env, log):
    start = time.monotonic()
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.run([*TORCHRUN, f"--nproc_per_node={nproc}", "-m", "src.train", "--config", str(config)],
                              env=env, stdout=f, stderr=subprocess.STDOUT)
    return proc.returncode, time.monotonic() - start


def tail(path, n=60):
    try:
        return "".join(Path(path).read_text(encoding="utf-8", errors="ignore").splitlines(True)[-n:])
    except OSError:
        return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="data/configs/training/proposal04_smoke.yaml")
    p.add_argument("--target", default="data/configs/training/proposal04_a2.yaml")
    p.add_argument("--report", required=True)
    p.add_argument("--scratch", default=os.environ.get("FONGBE_SCRATCH", "/kaggle/temp") + "/p04_smoke")
    p.add_argument("--resume-step", type=int, default=80)
    p.add_argument("--compare-steps", type=int, default=10)
    p.add_argument("--worst-first", type=int, default=8)
    a = p.parse_args()
    cfg, target = load_config(a.config), load_config(a.target)
    nproc = cfg["training"]["num_devices"]
    scratch, report_path = Path(a.scratch), Path(a.report)
    report_dir = report_path.parent
    if scratch.exists():
        shutil.rmtree(scratch)
    report_dir.mkdir(parents=True, exist_ok=True)
    base = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", FONGBE_WORST_FIRST=str(a.worst_first))
    base.pop("FONGBE_RESUME", None)
    base.pop("FONGBE_STOP_AT_STEP", None)
    report = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": a.config, "target": a.target,
              "mode": "GPU smoke only (not a training run)", "gates": {}, "warnings": []}

    run_a = scratch / "a" / cfg["run_name"]
    env_a = dict(base, FONGBE_OUTPUT_ROOT=str(scratch / "a"), FONGBE_KEEP_RESUME_STEPS=str(a.resume_step))
    code_a, seconds_a = launch(project_path(a.config), nproc, env_a, report_dir / "run_a.log")
    report["run_a"] = {"exit_code": code_a, "seconds": round(seconds_a, 1)}
    report["gates"]["run_a_completed"] = code_a == 0
    train_a = records(run_a / "logs/train.jsonl")
    if code_a != 0:
        text = tail(report_dir / "run_a.log")
        report["run_a"]["oom"] = "OutOfMemoryError" in text or "CUDA out of memory" in text
        report["run_a"]["log_tail"] = text[-4000:]

    if train_a:
        losses = [r["train_loss"] for r in train_a]
        k = min(20, max(1, len(losses) // 3))
        report["loss"] = {"first": losses[0], "mean_first": statistics.mean(losses[:k]),
                          "mean_last": statistics.mean(losses[-k:]), "steps": len(losses)}
        report["gates"]["loss_finite"] = all(x == x and abs(x) != float("inf") for x in losses)
        report["gates"]["loss_decreasing"] = report["loss"]["mean_last"] < report["loss"]["mean_first"]
        steady = [r for r in train_a if r["step"] > a.worst_first + 5] or train_a
        rate = statistics.median(r["audio_seconds_per_second"] for r in steady)
        sec_step = statistics.median(r["seconds_per_step"] for r in steady)
        peaks = [max(r["peak_gpu_gb_per_rank"]) for r in train_a]
        rows, _ = filter_rows(read_csv(project_path(target["data"]["train_csv"])), target["data"])
        target_audio = sum(float(r["duration"]) for r in rows) * target["training"]["max_epochs"]
        total = target["training"]["scheduler"].get("total_steps")
        hours = target_audio / rate / 3600
        report["throughput"] = {
            "audio_seconds_per_second_median": rate, "seconds_per_step_median": sec_step,
            "peak_gpu_gb_max": max(peaks), "peak_gpu_gb_worst_first_steps": max(peaks[:a.worst_first]),
            "skipped_updates": train_a[-1]["skipped_updates"],
            "projected_target_hours_from_audio": round(hours, 2),
            "projected_target_hours_from_steps": round(total * sec_step / 3600, 2) if total else None,
            "target_epochs": target["training"]["max_epochs"], "target_audio_hours": round(target_audio / 3600, 1)}
        if hours > 30:
            report["warnings"].append(f"A2 projected {hours:.1f} h > 30 h: cut epochs (not data) and report")
        if max(peaks) > 14.0:
            report["warnings"].append(f"peak GPU memory {max(peaks):.1f} GB is close to the 15 GB T4 limit")
    manifest = run_a / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        report["manifest"] = {k: m.get(k) for k in ("optimizer", "parameters", "schedule_total_steps", "pretrained",
                                                     "loading_info", "devices", "disk_free_gb", "train_filter")}
        report["gates"]["pretrained_loaded"] = bool(m.get("loading_info")) and m["parameters"] > 5e8
    metrics = run_a / "predictions/latest/metrics.json"
    if metrics.exists():
        report["validation_at_end"] = {k: {kk: v.get(kk) for kk in ("leaderboard_score", "syllable_wer", "loss")}
                                       for k, v in json.loads(metrics.read_text(encoding="utf-8")).items()}

    copy = run_a / f"checkpoints/step{a.resume_step}.pt"
    if code_a == 0 and copy.exists():
        stop = a.resume_step + a.compare_steps
        env_b = dict(base, FONGBE_OUTPUT_ROOT=str(scratch / "b"), FONGBE_RESUME=str(copy),
                     FONGBE_STOP_AT_STEP=str(stop), WANDB_DISABLED="true")
        code_b, seconds_b = launch(project_path(a.config), nproc, env_b, report_dir / "run_b.log")
        train_b = records(scratch / "b" / cfg["run_name"] / "logs/train.jsonl")
        by_a = {r["step"]: r for r in train_a}
        rows = []
        for r in train_b:
            if a.resume_step < r["step"] <= stop and r["step"] in by_a:
                ra = by_a[r["step"]]
                rows.append({"step": r["step"], "loss_a": ra["train_loss"], "loss_b": r["train_loss"],
                             "abs_diff": abs(ra["train_loss"] - r["train_loss"]),
                             "rel_diff": abs(ra["train_loss"] - r["train_loss"]) / max(abs(ra["train_loss"]), 1e-12),
                             "same_samples": ra["samples"] == r["samples"]})
        report["resume"] = {"exit_code": code_b, "seconds": round(seconds_b, 1), "steps": rows,
                            "max_abs_diff": max((x["abs_diff"] for x in rows), default=None),
                            "first_step_abs_diff": rows[0]["abs_diff"] if rows else None}
        report["gates"]["resume_same_data_order"] = bool(rows) and len(rows) == a.compare_steps and all(
            x["same_samples"] for x in rows)
        # Plan target 1e-4: the first resumed step has identical parameters (GPU kernels are not bit-exact);
        # later steps are reported, not gated (fp16 nondeterminism accumulates).
        report["gates"]["resume_first_step_loss_within_1e-4"] = bool(rows) and rows[0]["abs_diff"] <= 1e-4
        if code_b != 0:
            report["resume"]["log_tail"] = tail(report_dir / "run_b.log")[-4000:]
    else:
        report["gates"]["resume_ran"] = False

    # Keep small artifacts only; multi-GB checkpoints stay in scratch and are deleted.
    for name, run in (("a", run_a), ("b", scratch / "b" / cfg["run_name"])):
        for sub in ("logs", "reports", "charts", "predictions/latest"):
            if (run / sub).exists():
                shutil.copytree(run / sub, report_dir / name / sub, dirs_exist_ok=True)
        for f in ("manifest.json", "status.json", "console.log"):
            if (run / f).exists():
                shutil.copy2(run / f, report_dir / name / f)
        if (run / "wandb").exists():
            shutil.copytree(run / "wandb", report_dir / name / "wandb", dirs_exist_ok=True)
    shutil.rmtree(scratch, ignore_errors=True)
    report["passed"] = all(report["gates"].values()) and bool(report["gates"])
    atomic_json(report_path, report)
    print(json.dumps({k: report.get(k) for k in ("passed", "gates", "warnings", "throughput", "loss", "resume")},
                     indent=2, default=str), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
