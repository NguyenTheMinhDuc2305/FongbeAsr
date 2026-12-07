"""Restartable single-node DDP CTC training (NCCL on two T4 GPUs): Zipformer-S from scratch (proposal01)
or w2v-BERT 2.0 fine-tuning with AdamW (proposal04)."""
import argparse
import collections
from contextlib import nullcontext
import gc
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
import numpy as np
import torch
import yaml
from src.charts import plot
from src.checkpoint import atomic_torch_save, capture_rng, restore_rng, export_best, export_snapshot
from src.common import (append_jsonl, atomic_json, audio_root, git_info, identity,
                        json_hash, load_config, project_path, read_csv, run_dir, sha256)
from src.dataset import SpeechDataset, duration_steps, make_loader, preflight, specaugment
from src.distributed import DistributedContext, assert_ranks_synchronized, optimizer_step
from src.evaluate import evaluate
from src.model import build_model, ctc_losses, load_transient_state, transient_state
from src.optim import LinearWarmupDecay, build_adamw, is_zero
from src.tokenizer import CharacterTokenizer
from src.tracking import Tracker
from src.vendor.icefall.optim import ScaledAdam, Eden


def apply_pseudo_labels(rows, dcfg):
    """Optional overlay of Teacher pseudo-labels onto 'uncertain' rows, keeping train.csv SHA256 intact."""
    pl_path = os.environ.get("FONGBE_PSEUDO_LABELS") or dcfg.get("pseudo_labels_csv")
    if not pl_path:
        return rows, None
    pl_rows = read_csv(project_path(pl_path))
    max_seg_wer = dcfg.get("pseudo_max_seg_wer")
    min_logprob = dcfg.get("pseudo_min_logprob")
    by_id = {}
    for r in pl_rows:
        pred = (r.get("pred_transcription") or r.get("transcription") or "").strip()
        if not pred:
            continue
        if max_seg_wer is not None and float(r.get("seg_wer", 0.0)) > float(max_seg_wer):
            continue
        if min_logprob is not None and float(r.get("mean_logprob", 0.0)) < float(min_logprob):
            continue
        by_id[r["id"]] = pred
    kept, stats = [], {"input": len(rows), "replaced": 0, "dropped_uncertain": 0, "kept_clean": 0}
    for r in rows:
        if r.get("source") == "uncertain":
            if r["id"] in by_id:
                nr = dict(r)
                nr["transcription"] = by_id[r["id"]]
                kept.append(nr)
                stats["replaced"] += 1
            else:
                stats["dropped_uncertain"] += 1
        else:
            kept.append(r)
            stats["kept_clean"] += 1
    stats["kept_total"] = len(kept)
    stats["kept_hours"] = round(sum(float(r["duration"]) for r in kept) / 3600, 3)
    return kept, stats


def filter_rows(rows, dcfg):
    """Allowed DROP options only (no waveform cutting): label sources and a maximum duration.
    Returns kept rows and a per-source report of what was dropped (count, hours)."""
    sources, limit = dcfg.get("sources"), dcfg.get("drop_longer_than")
    report = collections.defaultdict(lambda: {"input": 0, "input_hours": 0.0, "kept": 0, "kept_hours": 0.0,
                                              "dropped_source": 0, "dropped_long": 0, "dropped_long_hours": 0.0})
    kept = []
    for r in rows:
        src, d = r.get("source", "unknown"), float(r["duration"])
        e = report[src]
        e["input"] += 1
        e["input_hours"] += d / 3600
        if sources and src not in sources:
            e["dropped_source"] += 1
        elif limit and d > limit:
            e["dropped_long"] += 1
            e["dropped_long_hours"] += d / 3600
        else:
            e["kept"] += 1
            e["kept_hours"] += d / 3600
            kept.append(r)
    out = {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in report.items()}
    return kept, {"sources": sources, "drop_longer_than": limit, "per_source": out,
                  "kept": len(kept), "kept_hours": round(sum(float(r["duration"]) for r in kept) / 3600, 3)}


def planned_steps(rows, tcfg, world_size):
    """Optimizer updates for max_epochs (skipped AMP updates aside); deterministic from (seed, epoch)."""
    total = 0
    for epoch in range(tcfg["max_epochs"]):
        n = len(duration_steps(rows, tcfg["max_duration_per_gpu"], tcfg["max_utterances_per_batch"],
                               tcfg["bucket_size"], tcfg["seed"], epoch, world_size))
        total += math.ceil(n / tcfg["gradient_accumulation"])
    return total


def verify_artifacts(cfg):
    manifest = json.loads(project_path(cfg["data"]["manifest"]).read_text(encoding="utf-8"))
    for name, key in (("train", "train_csv"), ("valid_general", "valid_general_csv"),
                      ("valid_religious", "valid_religious_csv")):
        if sha256(project_path(cfg["data"][key])) != manifest["summary"][name]["sha256"]:
            raise ValueError(f"Split hash mismatch: {name}")
    if sha256(project_path(cfg["tokenizer"]) / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer hash mismatch")
    if cfg["data"]["max_train_seconds"] != manifest.get("max_train_seconds", cfg["data"]["max_train_seconds"]):
        raise ValueError("Duration filter differs from saved split; prepare a new version first")
    tokenizer = CharacterTokenizer(project_path(cfg["tokenizer"]))
    if tokenizer.config["normalizer_sha256"] != sha256(project_path("data/normalize.py")):
        raise ValueError("Normalizer changed since tokenizer preparation")
    if tokenizer.config["fit_split_sha256"] != manifest["summary"]["train"]["sha256"]:
        raise ValueError("Tokenizer was fitted on a different split")
    return tokenizer


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(config):
    cfg = load_config(config)
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    context = DistributedContext(cfg["training"])
    try:
        _train(cfg, context)
    finally:
        context.close()


def _train(cfg, ctx):
    tcfg, device = cfg["training"], ctx.device
    seed_everything(tcfg["seed"])
    torch.backends.cudnn.benchmark = False
    tokenizer = verify_artifacts(cfg)
    fingerprint = identity(cfg)
    run, root = run_dir(cfg), audio_root(cfg)
    resume_path = os.environ.get("FONGBE_RESUME") or cfg["resume"]["checkpoint"]
    saved = None
    if resume_path:
        # Only load trusted own full resume files (pickle); inference weights are weights_only-safe.
        # mmap: both ranks share the page cache instead of each holding a multi-GB copy in RAM.
        saved = torch.load(resume_path, map_location="cpu", weights_only=False,
                           mmap=os.environ.get("FONGBE_RESUME_MMAP", "1") == "1")
        if saved.get("format") != "fongbe_resume_v3":
            raise ValueError("Need a v3 last.pt (DDP + per-rank module state); older checkpoints need a warm-start run")
        if saved["world_size"] != ctx.world_size:
            raise ValueError("Exact resume requires the same world_size")
        if saved["identity"]["sha256"] != fingerprint["sha256"]:
            raise ValueError("Resume rejected: config/code/tokenizer/split fingerprint differs")

    def prepare_run():
        if run.exists() and not resume_path and any(run.iterdir()):
            raise FileExistsError(f"{run} exists: select a new run_name or explicitly resume last.pt")
        existing_manifest = run / "manifest.json"
        if existing_manifest.exists():
            existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
            if existing["identity"]["sha256"] != fingerprint["sha256"]:
                raise ValueError("Output directory belongs to a different experiment")
        run.mkdir(parents=True, exist_ok=True)
        (run / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                                                 encoding="utf-8", newline="\n")
        if (root / "download_manifest.json").exists():
            atomic_json(run / "reports/download_manifest.json",
                        json.loads((root / "download_manifest.json").read_text(encoding="utf-8")))
    ctx.primary_call(prepare_run)
    handlers = [logging.StreamHandler()]
    if ctx.primary:
        handlers.append(logging.FileHandler(run / "console.log", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO if ctx.primary else logging.WARNING,
                        format=f"%(asctime)s rank={ctx.rank} %(levelname)s %(message)s",
                        handlers=handlers, force=True)
    rows, filter_report = filter_rows(read_csv(project_path(cfg["data"]["train_csv"])), cfg["data"])
    rows, pl_report = apply_pseudo_labels(rows, cfg["data"])
    if pl_report is not None:
        filter_report["pseudo_labels"] = pl_report
        logging.info("Pseudo-label overlay: %s", json.dumps(pl_report))
    ctx.primary_call(lambda: atomic_json(run / "reports/train_filter.json", filter_report))
    logging.info("Training rows after source/duration filter: %s", json.dumps(filter_report))
    speed_perturb = cfg.get("augmentation", {}).get("speed_perturb") or None
    max_speed = max(float(s) for s in speed_perturb) if speed_perturb else 1.0
    def check_audio():
        kept = preflight(rows, root, tokenizer, cfg["features"], True, run / "reports/train_preflight.json",
                         cfg["model"], max_speed=max_speed)
        for name in ("general", "religious"):
            preflight(read_csv(project_path(cfg["data"][f"valid_{name}_csv"])), root, tokenizer,
                      cfg["features"], False, run / f"reports/valid_{name}_preflight.json", cfg["model"])
        kept_ids = {r["id"] for r in kept}
        return [r["id"] for r in rows if r["id"] not in kept_ids]
    rejected = set(ctx.primary_call(check_audio))
    rows = [r for r in rows if r["id"] not in rejected]
    effective_ids = json_hash([r["id"] for r in rows])
    if saved and saved["effective_train_ids"] != effective_ids:
        raise ValueError("Usable audio set changed since checkpoint")
    dataset = SpeechDataset(rows, root, tokenizer, cfg["features"], speed_perturb=speed_perturb)
    if cfg["model"].get("pretrained"):
        def prefetch():  # one download into the shared HF cache, then every rank loads from disk
            from huggingface_hub import snapshot_download
            snapshot_download(cfg["model"]["pretrained"], revision=cfg["model"]["revision"],
                              allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"])
        ctx.primary_call(prefetch)
    raw_model = build_model(cfg["model"], tokenizer, cfg["features"].get("num_mel_bins")).to(device)
    if saved:
        raw_model.load_state_dict(saved["model"])
    else:
        init_weights = os.environ.get("FONGBE_INIT_WEIGHTS") or tcfg.get("init_weights")
        if init_weights:
            payload = torch.load(init_weights, map_location="cpu", weights_only=True)
            sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
            raw_model.load_state_dict(sd, strict=True)
            logging.info("Warm-started model weights from %s (step=%s)", init_weights,
                         payload.get("step") if isinstance(payload, dict) else "unknown")
    model = ctx.wrap(raw_model)
    ocfg = dict(tcfg["optimizer"])
    scfg = dict(tcfg["scheduler"])
    total_steps = None
    if ocfg["name"] == "ScaledAdam":
        ocfg.pop("name")
        ocfg["betas"] = tuple(ocfg["betas"])
        optimizer = ScaledAdam(raw_model.named_parameters(), **ocfg)
        if scfg.pop("name") != "Eden":
            raise ValueError("ScaledAdam runs use the Eden scheduler")
        scheduler = Eden(optimizer, **scfg)
    else:
        optimizer = build_adamw(raw_model, ocfg, ctx.world_size)
        if scfg["name"] != "linear_warmup_decay":
            raise ValueError("AdamW runs use scheduler linear_warmup_decay")
        total_steps = scfg.get("total_steps") or planned_steps(rows, tcfg, ctx.world_size)
        scheduler = LinearWarmupDecay(optimizer, total_steps, scfg.get("warmup_fraction"), scfg.get("warmup_steps"))
        logging.info("AdamW (%s): peak lr %.3g, %s total steps, %s warm-up", type(optimizer).__name__,
                     ocfg["lr"], total_steps, scheduler.warmup)
    precision = tcfg["precision"]
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("precision must be fp32, fp16 or bf16")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("T4 does not support bf16; use fp16")
    amp = device.type == "cuda" and precision != "fp32"
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and precision == "fp16",
                                  init_scale=float(tcfg.get("amp_init_scale", 1.0)))
    icefall_scale_policy = tcfg.get("amp_icefall_scale_policy", True)
    ckcfg = cfg.get("checkpointing", {})
    embed_best = ckcfg.get("embed_best_in_resume", True)
    state = {"step": 0, "epoch": 0, "batch_index": 0, "best_wer": None, "best_step": None, "last_eval_step": -1,
             "skipped_updates": 0, "consecutive_skips": 0, "wall_seconds": 0.0,
             "log_loss_sum": 0.0, "log_sample_count": 0}
    if saved:
        if saved.get("optimizer_sharded"):
            if not is_zero(optimizer):
                raise ValueError("Sharded ZeRO checkpoint requires ZeroRedundancyOptimizer")
            rp = Path(resume_path)
            shard_path = rp.with_name(f"{rp.stem}.optim_rank{ctx.rank}.pt")
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing ZeRO optimizer shard for rank {ctx.rank}: {shard_path}")
            shard_sd = torch.load(shard_path, map_location="cpu", weights_only=False,
                                  mmap=os.environ.get("FONGBE_RESUME_MMAP", "1") == "1")
            optimizer.optim.load_state_dict(shard_sd)
            del shard_sd
            gc.collect()
        else:
            optimizer.load_state_dict(saved["optimizer"])
        if os.environ.get("FONGBE_RESUME_CLONE_OPT", "0") == "1":
            target_opt = optimizer.optim if is_zero(optimizer) else optimizer
            for st in target_opt.state.values():
                for k, v in list(st.items()):
                    if torch.is_tensor(v):
                        st[k] = v.clone()
        scheduler.load_state_dict(saved["scheduler"])
        if saved.get("optimizer_sharded"):
            scheduler.step_batch(saved["state"]["step"])
        scaler.load_state_dict(saved["rank_states"][ctx.rank]["scaler"])
        load_transient_state(raw_model, saved["rank_states"][ctx.rank]["modules"])
        state.update(saved["state"])
        def restore_files():
            for name, records in saved["logs"].items():
                p = run / "logs" / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                             encoding="utf-8", newline="\n")
            previous_best = Path(resume_path).resolve().parent.parent / "best/model.pt"
            if saved.get("best_payload") is not None:
                atomic_torch_save(run / "best/model.pt", saved["best_payload"])
                atomic_json(run / "best/tokenizer.json", tokenizer.config)
                atomic_json(run / "best/config.json", {"model": cfg["model"], "features": cfg["features"],
                                                       "step": saved["best_payload"]["step"]})
            elif saved["state"].get("best_step") is not None and previous_best.is_file():
                # Not embedded (saves GBs): carry the previous session's best export over, checking its step.
                payload = torch.load(previous_best, map_location="cpu", weights_only=True, mmap=True)
                if payload["step"] != saved["state"]["best_step"]:
                    raise ValueError("best/model.pt next to the resume file is not the recorded best step")
                if previous_best != (run / "best/model.pt").resolve():
                    (run / "best").mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(previous_best, run / "best/model.pt")
                    atomic_json(run / "best/tokenizer.json", tokenizer.config)
                    atomic_json(run / "best/config.json", {"model": cfg["model"], "features": cfg["features"],
                                                           "step": payload["step"]})
            elif saved["state"].get("best_step") is not None:
                logging.warning("Best export of step %s not found next to the resume file; it is only in the "
                                "previous session's output", saved["state"]["best_step"])
            else:
                for name in ("model.pt", "tokenizer.json", "config.json"):
                    (run / "best" / name).unlink(missing_ok=True)
        ctx.primary_call(restore_files)
        restore_rng(saved["rank_states"][ctx.rank]["rng"], device)
        del saved
    else:
        # Same initial parameters, different augmentation/stochastic branches on each rank.
        seed_everything(tcfg["seed"] + ctx.rank)
    nominal_step_seconds = tcfg["max_duration_per_gpu"] * ctx.world_size * tcfg["gradient_accumulation"]
    schedule_factor = nominal_step_seconds / tcfg["ref_duration"]
    hardware = ctx.gather(torch.cuda.get_device_name(device) if device.type == "cuda" else str(device))
    def write_manifest():
        atomic_json(run / "tokenizer/tokenizer.json", tokenizer.config)
        atomic_json(run / "manifest.json", {
            "identity": fingerprint, "effective_train_ids": effective_ids, "git": git_info(),
            "python": sys.version, "torch": str(torch.__version__),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "torchaudio", "numpy", "PyYAML", "soundfile", "rapidfuzz", "matplotlib")},
            "cuda_runtime": torch.version.cuda, "devices": hardware, "world_size": ctx.world_size,
            "batching": {"max_duration_per_gpu": tcfg["max_duration_per_gpu"],
                         "max_utterances_per_batch": tcfg["max_utterances_per_batch"],
                         "nominal_audio_seconds_per_step": nominal_step_seconds,
                         "model_schedule_factor": schedule_factor},
            "parameters": sum(p.numel() for p in raw_model.parameters()), "train_utterances": len(rows),
            "train_filter": filter_report, "schedule_total_steps": total_steps,
            "optimizer": type(optimizer).__name__,
            "pretrained": {k: cfg["model"].get(k) for k in ("pretrained", "revision")},
            "loading_info": getattr(raw_model, "loading_info", None),
            "resume_from": str(resume_path) if resume_path else None,
            "runtime_audio_root": str(root), "runtime_output": str(run),
            "disk_free_gb": round(shutil.disk_usage(run).free / 1e9, 1),
            "notes": ("DDP, native PyTorch Swoosh, plain CTC, scratch; not paper reproduction."
                      if cfg["model"]["type"] == "zipformer_ctc" else
                      "DDP, w2v-BERT 2.0 full fine-tuning, plain CTC on 37 NFD characters, AdamW.")})
    ctx.primary_call(write_manifest)
    tracker = Tracker(cfg, run, fingerprint, git_info(), {"schedule_total_steps": total_steps,
                      "train_utterances": len(rows), "train_hours": filter_report["kept_hours"],
                      "world_size": ctx.world_size, "devices": hardware}, enabled=ctx.primary)
    stop_at = int(os.environ["FONGBE_STOP_AT_STEP"]) if os.environ.get("FONGBE_STOP_AT_STEP") else None
    # Kaggle: the notebook exports an absolute pause deadline (session start + budget) so download/setup/smoke
    # time is accounted for; training pauses cleanly (checkpoint) before the hard 12 h limit.
    deadline = float(os.environ.get("FONGBE_DEADLINE_UNIX") or "inf")
    worst_first = int(os.environ.get("FONGBE_WORST_FIRST") or 0)
    keep_copies = {int(x) for x in os.environ.get("FONGBE_KEEP_RESUME_STEPS", "").split(",") if x.strip()}
    logging.info("Run %s: ranks=%s parameters=%s train=%s resume step=%s", cfg["run_name"], ctx.world_size,
                 sum(p.numel() for p in raw_model.parameters()), len(rows), state["step"])
    stopped = {"requested": False}
    def stop_handler(signum, frame):
        stopped["requested"] = True
    old_handlers = {sig: signal.signal(sig, stop_handler) for sig in (signal.SIGINT, signal.SIGTERM)}
    start, prior_wall = time.monotonic(), state["wall_seconds"]
    loss_sum, loss_count = state["log_loss_sum"], state["log_sample_count"]

    last_saved = {"key": None}
    sync_tolerance = float(tcfg.get("replica_sync_tolerance", 0.0))

    def resync(where):
        event = assert_ranks_synchronized(raw_model, ctx, where, sync_tolerance)
        if event is not None:
            state["replica_resyncs"] = state.get("replica_resyncs", 0) + 1
            logging.warning("Replica resync at %s: max|diff| %.3g (%s, %s tensors), grad norms %s", where,
                            event["max_abs_diff"], event["tensor"], event["differing_tensors"], event["grad_norms"])
            ctx.primary_call(lambda: append_jsonl(run / "logs/replica_sync.jsonl", {"step": state["step"], **event}))

    def save():
        key = (state["step"], state["epoch"], state["batch_index"], state["last_eval_step"])
        if key == last_saved["key"]:  # nothing changed since the previous save (multi-GB files)
            return
        last_saved["key"] = key
        resync(f"step {state['step']}")
        rank_states = ctx.gather({"rng": capture_rng(device), "scaler": scaler.state_dict(),
                                  "modules": transient_state(raw_model)})
        sharded_zero = is_zero(optimizer)
        last = run / "checkpoints/last.pt"
        def write_checkpoint():
            state.update(wall_seconds=prior_wall + time.monotonic()-start,
                         log_loss_sum=loss_sum, log_sample_count=loss_count)
            logs = {}
            for name in ("train.jsonl", "eval.jsonl"):
                p = run / "logs" / name
                logs[name] = [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
            best_path = run / "best/model.pt"
            best = (torch.load(best_path, map_location="cpu", weights_only=True)
                    if embed_best and best_path.exists() else None)
            need = 1.3 * sum(t.numel() * t.element_size() for t in raw_model.state_dict().values()) * 3
            if last.exists() and shutil.disk_usage(run).free < need + 2e9:
                # Not enough room for an atomic replace: drop the older file first (logged, rare).
                logging.warning("Low disk (%.1f GB free): removing previous last.pt before writing",
                                shutil.disk_usage(run).free / 1e9)
                last.unlink()
            model_cpu = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
            payload = {
                "format": "fongbe_resume_v3", "identity": fingerprint, "world_size": ctx.world_size,
                "effective_train_ids": effective_ids, "model": model_cpu,
                "optimizer": None if sharded_zero else optimizer.state_dict(),
                "optimizer_sharded": sharded_zero,
                "scheduler": scheduler.state_dict(),
                "rank_states": rank_states, "state": dict(state), "logs": logs, "best_payload": best}
            atomic_torch_save(last, payload)
            del model_cpu, payload
            gc.collect()
            if state["step"] in keep_copies:  # smoke: resume-equality test needs an intermediate file
                shutil.copyfile(last, run / f"checkpoints/step{state['step']}.pt")
            logging.info("Saved step=%s checkpoint (all rank RNG/scaler states, sharded_zero=%s)",
                         state["step"], sharded_zero)
        ctx.primary_call(write_checkpoint)
        if sharded_zero:
            # Save each rank's local ZeRO optimizer shard sequentially to avoid consolidate_state_dict()
            # CPU RAM spikes (which OOM-killed 33 GB Kaggle hosts on 600M-param w2v-BERT).
            for r in range(ctx.world_size):
                if ctx.rank == r:
                    shard_file = last.with_name(f"{last.stem}.optim_rank{r}.pt")
                    shard_sd = optimizer.optim.state_dict()
                    atomic_torch_save(shard_file, shard_sd)
                    del shard_sd
                    gc.collect()
                    if state["step"] in keep_copies:
                        shutil.copyfile(shard_file, run / f"checkpoints/step{state['step']}.optim_rank{r}.pt")
                ctx.barrier()

    def log_eval_to_tracker(record, scores, wer):
        tracker.log({("valid/" + k): v for k, v in record.items() if k != "step"}, state["step"])
        best = wer if state["best_wer"] is None else min(wer, state["best_wer"])
        tracker.summary({"best_" + cfg["evaluation"]["primary_metric"]: best})
        details_path = run / "predictions/latest/details.json"
        images, tables = {"charts/loss": run / "charts/loss.png", "charts/metrics": run / "charts/metrics.png"}, {}
        if details_path.exists():
            details = json.loads(details_path.read_text(encoding="utf-8"))
            speakers = details.get("general", {}).get("per_speaker", [])
            tables["valid/per_speaker_general"] = (
                ["speaker_id", "utterances", "leaderboard_score", "syllable_wer", "conditional_ter"],
                [[r["speaker_id"], r["utterances"], r["leaderboard_score"], r["syllable_wer"], r["conditional_ter"]]
                 for r in speakers])
            confusion = plot_confusion(details["all"]["tone_confusion"], run / "charts/tone_confusion.png",
                                       state["step"])
            if confusion:
                images["valid/tone_confusion"] = confusion
        tracker.log_media(state["step"], images, tables)

    def do_eval():
        scores = evaluate(raw_model, tokenizer, cfg, root, device, run / "predictions/latest", distributed=ctx)
        def log_eval():
            record = {"step": state["step"], "epoch": state["epoch"]}
            for name, score in scores.items():
                record.update({f"{name}_{k}": v for k, v in score.items()})
            append_jsonl(run / "logs/eval.jsonl", record)
            # Selection metric (lower is better): corpus syllable-WER or the official leaderboard score.
            wer = scores["all"][cfg["evaluation"]["primary_metric"].removeprefix("all_")]
            if state["best_wer"] is None or wer < state["best_wer"]:
                export_best(run, raw_model, tokenizer, cfg, state["step"], fingerprint)
            keep = ckcfg.get("keep_snapshots", 0)
            if keep and shutil.disk_usage(run).free > ckcfg.get("snapshot_min_free_gb", 8) * 1e9:
                export_snapshot(run, raw_model, tokenizer, cfg, state["step"], fingerprint, keep)
            elif keep:
                logging.warning("Snapshot at step %s skipped: low disk", state["step"])
            plot(run)
            log_eval_to_tracker(record, scores, wer)
            logging.info("Validation step=%s general=%.4f religious=%.4f all=%.4f leaderboard=%.4f", state["step"],
                         scores["general"]["syllable_wer"], scores["religious"]["syllable_wer"],
                         scores["all"]["syllable_wer"], scores["all"]["leaderboard_score"])
            return wer
        wer = ctx.primary_call(log_eval)
        if state["best_wer"] is None or wer < state["best_wer"]:
            state["best_wer"], state["best_step"] = wer, state["step"]
        state["last_eval_step"] = state["step"]
        model.train()

    durations = [float(r["duration"]) for r in rows]
    window = {"start": time.monotonic(), "audio": 0.0, "steps": 0}
    finished, pause = False, False
    try:
        while state["epoch"] < tcfg["max_epochs"]:
            epoch = state["epoch"]
            batches = duration_steps(rows, tcfg["max_duration_per_gpu"], tcfg["max_utterances_per_batch"],
                                     tcfg["bucket_size"], tcfg["seed"], epoch, ctx.world_size)
            if worst_first and epoch == 0:
                # Smoke only (operational env, same on every rank and on resume): the most memory-hungry
                # microbatches (sum of squared durations ~ attention memory) go first -> OOM shows up at once.
                cost = lambda step: max(sum(durations[i] ** 2 for i in mb) for mb in step)
                order = sorted(range(len(batches)), key=lambda j: -cost(batches[j]))[:worst_first]
                chosen = set(order)
                batches = [batches[j] for j in order] + [b for j, b in enumerate(batches) if j not in chosen]
            cursor = state["batch_index"]
            local_batches = [step[ctx.rank] for step in batches[cursor:]]
            loader = iter(make_loader(dataset, local_batches, tcfg["num_workers"], tcfg["seed"]+epoch+ctx.rank))
            model.train()
            while cursor < len(batches):
                pause = ctx.any(stopped["requested"] or time.monotonic()-start >= tcfg["session_hours"]*3600
                                or (stop_at is not None and state["step"] >= stop_at)
                                or time.time() >= deadline)
                if pause:
                    break
                if tcfg["max_steps"] is not None and state["step"] >= tcfg["max_steps"]:
                    finished = True
                    break
                count = min(tcfg["gradient_accumulation"], len(batches)-cursor)
                samples = sum(len(mb) for j in range(cursor, cursor+count) for mb in batches[j])
                step_audio = sum(durations[i] for j in range(cursor, cursor+count) for mb in batches[j] for i in mb)
                optimizer.zero_grad(set_to_none=True)
                # icefall get_adjusted_batch_count: schedules advance per ref_duration of nominal audio.
                raw_model.set_step(state["step"] * schedule_factor)
                scheduler.step_epoch(epoch)
                scheduler.step_batch(state["step"])
                # Accumulate on device: no host sync inside the microbatch loop.
                update_loss = torch.zeros((), dtype=torch.float64, device=device)
                for micro in range(count):
                    batch = next(loader)
                    features = batch["features"].to(device, non_blocking=True)
                    if cfg["augmentation"].get("type", "fbank_specaugment") == "fbank_specaugment":
                        features = specaugment(features, batch["feature_lengths"], cfg["augmentation"])
                    with ctx.accumulation_context(model, synchronize=micro == count-1):
                        with torch.autocast("cuda", dtype=dtype) if amp else nullcontext():
                            probs, lengths = model(features, batch["feature_lengths"].to(device, non_blocking=True))
                        with torch.autocast(device.type, enabled=False):
                            losses = ctc_losses(probs.float(), lengths, batch, tokenizer.blank_id,
                                                raw_model.output_lengths)
                            # DDP averages gradients: compensate so every GLOBAL utterance has weight 1/N.
                            loss = losses.sum() * ctx.world_size / samples
                        scaler.scale(loss).backward()
                    update_loss += losses.detach().sum()
                # Nonfinite loss implies nonfinite grads: checked once, synchronized across ranks.
                successful = optimizer_step(raw_model, optimizer, scaler, ctx, tcfg.get("max_grad_norm"))
                cursor += count
                state["batch_index"] = cursor
                window["audio"] += step_audio
                if not successful:
                    state["skipped_updates"] += 1
                    state["consecutive_skips"] += 1
                    logging.warning("Skipped update (nonfinite grads), amp_scale=%.3g, consecutive=%s",
                                    scaler.get_scale(), state["consecutive_skips"])
                    if state["consecutive_skips"] > 20 or scaler.get_scale() < 1e-5:
                        raise FloatingPointError("Training diverged (20+ consecutive AMP skips or scale < 1e-5). "
                                                 "Inspect logs; resume an earlier last.pt with safer settings.")
                    continue
                state["consecutive_skips"] = 0
                state["step"] += 1
                window["steps"] += 1
                if icefall_scale_policy and scaler.is_enabled() and state["step"] % 100 == 0:
                    # icefall fp16 policy: keep the scale from collapsing (gradient underflow).
                    # Identical on all ranks because skip decisions are synchronized.
                    scale = scaler.get_scale()
                    if scale < 8.0 or (scale < 32.0 and state["step"] % 400 == 0):
                        scaler.update(new_scale=scale * 2.0)
                    if scale < 0.01:
                        logging.warning("Grad scale is small: %.3g", scale)
                if state["step"] == 1:
                    resync("first optimizer step")
                loss_sum += ctx.sum(update_loss.item())
                loss_count += samples
                if state["step"] % tcfg["log_every"] == 0:
                    norm = optimizer_step.last_grad_norm
                    grad_norm = float(norm) if norm is not None else None
                    peaks = ctx.gather(torch.cuda.max_memory_allocated(device)/1e9 if device.type == "cuda" else 0.0)
                    def log_train():
                        elapsed = time.monotonic() - window["start"]
                        record = {"step": state["step"], "epoch": epoch+cursor/len(batches),
                                  "train_loss": loss_sum/loss_count, "samples": loss_count,
                                  "seconds_per_step": elapsed / max(1, window["steps"]),
                                  "audio_seconds_per_second": window["audio"] / max(elapsed, 1e-9),
                                  "learning_rate": optimizer.param_groups[0]["lr"], "amp_scale": scaler.get_scale(),
                                  "skipped_updates": state["skipped_updates"],
                                  "wall_seconds": prior_wall+time.monotonic()-start, "world_size": ctx.world_size,
                                  "peak_gpu_gb_per_rank": peaks, "grad_norm": grad_norm}
                        append_jsonl(run / "logs/train.jsonl", record)
                        tracker.log({"train/loss": record["train_loss"], "train/lr": record["learning_rate"],
                                     "train/epoch": record["epoch"], "train/amp_scale": record["amp_scale"],
                                     "train/skipped_updates": record["skipped_updates"],
                                     "train/seconds_per_step": record["seconds_per_step"],
                                     "train/audio_seconds_per_second": record["audio_seconds_per_second"],
                                     "train/peak_gpu_gb": max(peaks), "train/grad_norm": grad_norm}, state["step"])
                        logging.info("step=%s epoch=%.3f loss=%.4f lr=%.5f scale=%.3g skipped=%s s/step=%.3f audio_x=%.0f",
                                     state["step"], record["epoch"], record["train_loss"], record["learning_rate"],
                                     record["amp_scale"], record["skipped_updates"], record["seconds_per_step"],
                                     record["audio_seconds_per_second"])
                    ctx.primary_call(log_train)
                    loss_sum = loss_count = 0
                    window = {"start": time.monotonic(), "audio": 0.0, "steps": 0}
                paused_at = time.monotonic()  # exclude eval/save time from the throughput window
                if state["step"] % tcfg["eval_every"] == 0:
                    do_eval()
                    save()
                elif state["step"] % tcfg["save_every"] == 0:
                    save()
                window["start"] += time.monotonic() - paused_at
            del loader
            if cursor == len(batches):
                state["epoch"] += 1
                state["batch_index"] = 0
                if tcfg["evaluate_each_epoch"] and state["last_eval_step"] != state["step"]:
                    do_eval()
                save()
            if finished or pause:
                break
        finished = finished or state["epoch"] >= tcfg["max_epochs"]
        if finished and state["last_eval_step"] != state["step"]:
            do_eval()
        save()
        def finish():
            plot(run)
            atomic_json(run / "status.json", {"status": "completed" if finished else "paused", **state})
            logging.info("%s. Persist Output: %s", "Completed" if finished else "Paused", run)
        ctx.primary_call(finish)
    finally:
        tracker.finish()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def plot_confusion(confusion, path, step):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels, m = confusion["labels"], np.array(confusion["matrix"], dtype=float)
    if not labels:
        return None
    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    names = {"0": "none", "1": "high", "2": "low", "3": "rising", "4": "falling", "5": "mid"}
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ticks = [names.get(x, x) for x in labels]
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=ticks, yticklabels=ticks,
           xlabel="hypothesis tone", ylabel="reference tone",
           title=f"Tone confusion (letters matched), validation, step {step}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plan(config):
    """Local dry run: data filter and planned optimizer steps from CSV durations (no audio, no GPU)."""
    cfg = load_config(config)
    rows, report = filter_rows(read_csv(project_path(cfg["data"]["train_csv"])), cfg["data"])
    tcfg = cfg["training"]
    steps = planned_steps(rows, tcfg, tcfg["num_devices"])
    seconds = sum(float(r["duration"]) for r in rows)
    print(json.dumps({"config": str(config), "filter": report, "planned_steps_for_max_epochs": steps,
                      "max_epochs": tcfg["max_epochs"], "max_steps": tcfg["max_steps"],
                      "scheduler_total_steps": tcfg["scheduler"].get("total_steps"),
                      "audio_hours_per_epoch": round(seconds / 3600, 2),
                      "mean_audio_seconds_per_step": round(seconds * tcfg["max_epochs"] / max(1, steps), 1)},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="data/configs/training/proposal01.yaml")
    p.add_argument("--plan", action="store_true", help="print data filter + planned steps, no training")
    a = p.parse_args()
    if a.plan:
        plan(a.config)
    else:
        train(a.config)
