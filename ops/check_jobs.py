#!/usr/bin/env python3
"""Check all active Kaggle training jobs, update local registries, and flag any stopped jobs.

Usage:
    .venv/bin/python -m ops.check_jobs
    .venv/bin/python -m ops.check_jobs --slugs fongbe-p04-a2-s1 fongbe-p04-a1-s1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops.kaggle_run import api_client, atomic_json, gmt7, normalized_status, now, poll, record_progress, stream_log, summarize_log
from src.common import ROOT

TERMINAL = {"complete", "error", "cancelled", "failed", "cleaned_up", "kernel_deleted"}


def check_one(state_path: Path, stream_budget: int = 12) -> dict:
    job = json.loads(state_path.read_text(encoding="utf-8"))
    if job.get("status") in ("cleaned_up", "kernel_deleted"):
        return job
    api, _, _ = api_client(job.get("account_env_key"))
    resp = api.kernels_status(job["kernel"])
    status = normalized_status(resp.status)

    if status in ("complete", "error", "cancelled", "failed"):
        # Full poll: downloads outputs (excluding checkpoints/), writes collected_summary.json & docs/results.md
        poll(state_path)
        return json.loads(state_path.read_text(encoding="utf-8"))

    # Still queued / running: quick non-blocking log sample + registry update
    job["status"] = status
    job["checked_utc"] = now()
    job["details"] = getattr(resp, "failure_message", None) or ""
    try:
        log = api.kernels_logs(job["kernel"]) or stream_log(api, job["kernel"], budget=stream_budget)
        (state_path.parent / "remote.log").write_text(log, encoding="utf-8", newline="\n")
        job["latest"] = summarize_log(log)
    except Exception as exc:
        job["log_fetch_error"] = type(exc).__name__
    atomic_json(state_path, job)
    record_progress(job)
    return job


def main() -> int:
    p = argparse.ArgumentParser(description="Periodic checker for Kaggle training jobs")
    p.add_argument("--slugs", nargs="*", help="Specific job slugs under .cache/kaggle/ (default: all active)")
    p.add_argument("--stream-budget", type=int, default=12, help="Seconds to sample SSE log for running jobs")
    a = p.parse_args()

    cache_dir = ROOT / ".cache/kaggle"
    if a.slugs:
        states = [cache_dir / s / "job.json" for s in a.slugs if (cache_dir / s / "job.json").is_file()]
    else:
        states = sorted(cache_dir.glob("*/job.json"))

    if not states:
        print("No Kaggle jobs found in .cache/kaggle/")
        return 0

    stopped = []
    running = []
    print(f"=== Kaggle Job Check @ {gmt7()} ===")
    for st_path in states:
        job = check_one(st_path, stream_budget=a.stream_budget)
        slug = job["slug"]
        status = job.get("status", "unknown")
        acct = job.get("account_env_key", "default")
        user = job.get("kaggle_username", "?")
        latest = job.get("latest", {})
        print(f"- {slug} ({job.get('experiment')}, {acct}/{user}): status={status}")
        if latest:
            print(f"    latest: {json.dumps(latest, ensure_ascii=False)}")
        if job.get("details"):
            print(f"    details: {job['details']}")
        if status in ("complete", "error", "cancelled", "failed"):
            stopped.append((slug, status, job.get("output_dir")))
        elif status in ("running", "queued", "submitted"):
            running.append(slug)

    print(f"\nSUMMARY: running={len(running)} {running} | stopped={len(stopped)} {[s[0] for s in stopped]}")
    if stopped:
        print("ACTION_REQUIRED: One or more notebooks have stopped!")
        for slug, status, out_dir in stopped:
            print(f"  -> {slug}: status={status}, output_dir={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
