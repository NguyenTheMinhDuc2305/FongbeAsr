"""Atomic checkpoints. Full resume files must only be loaded from trusted runs."""
import os
from pathlib import Path
import random
import numpy as np
import torch
from src.common import atomic_json


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    torch.save(value, tmp)
    os.replace(tmp, path)


def capture_rng(device=None):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device is not None and device.type == "cuda" else None}


def restore_rng(state, device=None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and device is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def inference_payload(model, tokenizer, cfg, step, fingerprint, dtype="fp32"):
    cast = DTYPES[dtype]
    weights = {k: (v.detach().to("cpu", cast) if v.is_floating_point() else v.detach().cpu())
               for k, v in model.state_dict().items()}
    if cfg["model"]["type"] == "zipformer_ctc":  # unchanged legacy format
        return {"format": "fongbe_zipformer_ctc_v1", "model_config": cfg["model"],
                "feature_config": cfg["features"], "tokenizer": tokenizer.config,
                "model": weights, "step": step, "identity": fingerprint}
    return {"format": "fongbe_ctc_v2", "model_config": cfg["model"], "hf_config": model.hf_config(),
            "feature_config": cfg["features"], "tokenizer": tokenizer.config, "dtype": dtype,
            "model": weights, "step": step, "identity": fingerprint}


def export_best(run, model, tokenizer, cfg, step, fingerprint):
    path = Path(run) / "best"
    dtype = cfg.get("checkpointing", {}).get("export_dtype", "fp32")
    atomic_torch_save(path / "model.pt", inference_payload(model, tokenizer, cfg, step, fingerprint, dtype))
    atomic_json(path / "tokenizer.json", tokenizer.config)
    atomic_json(path / "config.json", {"model": cfg["model"], "features": cfg["features"], "step": step})


def export_snapshot(run, model, tokenizer, cfg, step, fingerprint, keep):
    """Inference snapshot for checkpoint averaging (proposal08); keeps the newest `keep` files."""
    folder = Path(run) / "snapshots"
    dtype = cfg.get("checkpointing", {}).get("export_dtype", "fp32")
    atomic_torch_save(folder / f"step{step:07d}.pt", inference_payload(model, tokenizer, cfg, step, fingerprint, dtype))
    for old in sorted(folder.glob("step*.pt"))[:-keep]:
        old.unlink()


def load_inference(path, device, dtype=torch.float32):
    from src.model import ZipformerCTC, build_model
    from src.tokenizer import CharacterTokenizer
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") not in ("fongbe_zipformer_ctc_v1", "fongbe_ctc_v2"):
        raise ValueError("Not an exported Fongbe CTC model")
    tokenizer = CharacterTokenizer(config=payload["tokenizer"])
    if payload["format"] == "fongbe_zipformer_ctc_v1":
        model = ZipformerCTC(payload["model_config"], len(tokenizer), payload["feature_config"]["num_mel_bins"])
    else:
        model = build_model(payload["model_config"], tokenizer, hf_config=payload["hf_config"])
    weights = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in payload["model"].items()}
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), tokenizer, payload["feature_config"]
