"""Probe (Linux, 2-rank Gloo): how often does the w2v plain-AdamW DDP resume diverge, per variant?
Prints W2V_RESUME_PROBE <json>; writes w2v_resume_probe.json. Not a pytest test."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import yaml
from tests.test_training import fixture_config
from tests.test_w2vbert import tiny_config

VARIANTS = {"measure_resume": {}, "measure_fresh_4_steps": {}, "measure_resume_1thread": {"THREADS": "1"}}


def one(name, extra, seed):
    extra = dict(extra)
    threads = int(extra.pop("THREADS", "0") or 0)
    tmp = Path(tempfile.mkdtemp(prefix=f"probe_{name}_{seed}_"))
    base = tiny_config(gradient_checkpointing=True, layerdrop=0.5)
    base["data"]["sources"] = None
    base["training"]["scheduler"]["total_steps"] = 4
    base["training"]["optimizer"]["zero"] = False
    base["training"]["seed"] = seed
    base["tracking"]["wandb"] = False
    base["training"]["replica_sync_tolerance"] = 1.0  # measure, never raise
    cfg, path = fixture_config(tmp, base)
    steps = 4 if "fresh" in name else 2
    cfg["training"].update(num_devices=2, max_duration_per_gpu=1.0, gradient_accumulation=2,
                           max_epochs=4, max_steps=steps)
    if threads:
        cfg["training"]["cpu_threads"] = threads
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("FONGBE_RESUME", "FONGBE_AUDIO_ROOT", "FONGBE_OUTPUT_ROOT", "WORLD_SIZE", "RANK", "LOCAL_RANK")}
    env.update(extra, PYTHONWARNINGS="ignore")
    phases = ["full"] if "fresh" in name else ["full", "resume"]
    start = time.monotonic()
    proc = subprocess.run([sys.executable, "-m", "tests.ddp_runner", str(path), str(tmp), *phases],
                          capture_output=True, text=True, env=env, timeout=900)
    text = proc.stdout + proc.stderr
    sync = Path(cfg["paths"]["output_root"]) / cfg["run_name"] / "logs/replica_sync.jsonl"
    events = [json.loads(x) for x in sync.read_text().splitlines() if x.strip()] if sync.exists() else []
    return {"seed": seed, "ok": proc.returncode == 0, "diverged": bool(events) or "replicas diverged" in text,
            "events": events,
            "seconds": round(time.monotonic() - start, 1),
            "error": None if proc.returncode == 0 else text[-600:]}


def main():
    import torch
    seeds = [int(x) for x in os.environ.get("PROBE_SEEDS", "7,42,1,2,3,4,5,6").split(",")]
    report = {"torch": torch.__version__, "variants": {}}
    for name, extra in VARIANTS.items():
        runs = [one(name, extra, s) for s in seeds]
        diffs = [e["max_abs_diff"] for r in runs for e in r["events"]]
        report["variants"][name] = {"failures": sum(not r["ok"] for r in runs),
                                    "diverged": sum(r["diverged"] for r in runs),
                                    "max_abs_diff": max(diffs, default=0.0), "runs": runs}
        print(name, report["variants"][name]["failures"], "/", len(runs), flush=True)
    print("W2V_RESUME_PROBE", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "runs"}
                                          for k, v in report["variants"].items()}), flush=True)
    Path("w2v_resume_probe.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
