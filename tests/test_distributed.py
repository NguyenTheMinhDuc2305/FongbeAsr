"""Two-process Gloo tests: no GPU/account needed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import pytest
import yaml
from src.dataset import duration_steps
from tests.test_training import fixture_config


@pytest.mark.parametrize("n", [2, 3, 5, 9, 15, 17, 103])
def test_rank_microbatches_cover_each_sample_once(n):
    rows = [{"duration": i % 7 + 1} for i in range(n)]
    steps = duration_steps(rows, 14.0, 4, 32, 42, 0, 2)
    assert sorted(i for s in steps for mb in s for i in mb) == list(range(n))
    for s in steps:
        assert len(s) == 2 and all(s) and set(s[0]).isdisjoint(s[1])


def test_two_rank_training_resume(tmp_path):
    if os.name == "nt":
        try:
            torch.distributed.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            pytest.skip(f"This Windows torch build cannot create a Gloo device: {exc}")
    cfg, path = fixture_config(tmp_path)
    cfg["training"].update(num_devices=2, max_duration_per_gpu=1.0, gradient_accumulation=2,
                           max_epochs=2, max_steps=2)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = dict(os.environ)
    for k in ("FONGBE_RESUME", "FONGBE_AUDIO_ROOT", "FONGBE_OUTPUT_ROOT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
        env.pop(k, None)
    env["PYTHONWARNINGS"] = "ignore::FutureWarning"
    proc = subprocess.run([sys.executable, "-m", "tests.ddp_runner", str(path), str(tmp_path)],
                          capture_output=True, text=True, timeout=180, env=env)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]
    run = Path(cfg["paths"]["output_root"])/cfg["run_name"]
    full = torch.load(tmp_path/"full.pt", weights_only=False, map_location="cpu")
    resumed = torch.load(run/"checkpoints/last.pt", weights_only=False, map_location="cpu")
    assert resumed["world_size"] == 2 and len(resumed["rank_states"]) == 2
    assert resumed["state"]["step"] == 2
    for key in full["model"]:
        assert torch.equal(full["model"][key], resumed["model"][key]), key
    assert full["scheduler"] == resumed["scheduler"]
    metrics = json.loads((run/"predictions/latest/metrics.json").read_text())
    assert metrics["all"]["utterances"] == 4
    assert json.loads((run/"manifest.json").read_text())["batching"]["nominal_audio_seconds_per_step"] == 4.0


@pytest.mark.parametrize("optimizer_zero,seed", [(True, 42), (False, 42), (False, 7), (False, 123)])
def test_two_rank_w2vbert_zero_checkpointing_resume(tmp_path, optimizer_zero, seed):
    """proposal04 path under DDP: ZeRO-sharded AdamW (or plain), gradient checkpointing, encoder layerdrop
    (unused parameters differ per rank), exact resume from a step-1 file."""
    pytest.importorskip("transformers")
    if os.name == "nt":
        try:
            torch.distributed.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            pytest.skip(f"This Windows torch build cannot create a Gloo device: {exc}")
    from tests.test_w2vbert import tiny_config
    base = tiny_config(gradient_checkpointing=True, layerdrop=0.5)
    base["data"]["sources"] = None
    base["training"]["scheduler"]["total_steps"] = 4
    base["training"]["optimizer"]["zero"] = optimizer_zero
    base["training"]["seed"] = seed  # different layerdrop / masking draws per case
    base["tracking"]["wandb"] = False
    cfg, path = fixture_config(tmp_path, base)
    # cpu_threads=1: with 2 intra-op threads, Linux CPU kernels after a resume differed by one float32 rounding
    # step (1.5e-11, identical grad norms) between ranks on torch 2.11 (Kaggle probe r1); the strict bitwise
    # check (replica_sync_tolerance 0) must test synchronisation, not CPU threading nondeterminism.
    cfg["training"].update(num_devices=2, max_duration_per_gpu=1.0, gradient_accumulation=2,
                           max_epochs=2, max_steps=2, cpu_threads=1, replica_sync_tolerance=0.0)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = dict(os.environ)
    for k in ("FONGBE_RESUME", "FONGBE_AUDIO_ROOT", "FONGBE_OUTPUT_ROOT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
        env.pop(k, None)
    env["PYTHONWARNINGS"] = "ignore::FutureWarning"
    proc = subprocess.run([sys.executable, "-m", "tests.ddp_runner", str(path), str(tmp_path)],
                          capture_output=True, text=True, timeout=600, env=env)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]
    run = Path(cfg["paths"]["output_root"])/cfg["run_name"]
    full = torch.load(tmp_path/"full.pt", weights_only=False, map_location="cpu")
    resumed = torch.load(run/"checkpoints/last.pt", weights_only=False, map_location="cpu")
    assert resumed["state"]["step"] == 2 and len(resumed["rank_states"]) == 2
    if optimizer_zero:
        assert resumed.get("optimizer_sharded") is True and resumed["optimizer"] is None
        for r in range(2):
            shard = torch.load(run / f"checkpoints/last.optim_rank{r}.pt", weights_only=False, map_location="cpu")
            assert len(shard["state"]) > 0
    else:
        assert len(resumed["optimizer"]["state"]) > 0  # full optimizer state on rank 0
    for key in full["model"]:
        assert torch.equal(full["model"][key], resumed["model"][key]), key


def test_two_rank_resync_within_tolerance_and_raise_above(tmp_path):
    """Gloo: rank 1 perturbed by 1e-9 is resynchronised (event logged) under tolerance 1e-6; 1e-3 raises."""
    if os.name == "nt":
        try:
            torch.distributed.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            pytest.skip(f"This Windows torch build cannot create a Gloo device: {exc}")
    env = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "LOCAL_RANK")}
    proc = subprocess.run([sys.executable, "-m", "tests.resync_runner", str(tmp_path)],
                          capture_output=True, text=True, timeout=300, env=env)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads((tmp_path / "resync.json").read_text())
    assert result["small"]["max_abs_diff"] > 0 and result["small_synced"] is True
    assert result["large_raised"] is True
