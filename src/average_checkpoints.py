"""Average multiple exported Fongbe CTC inference checkpoints (Model Soup / SWA)."""
import argparse
from pathlib import Path
import torch
from src.checkpoint import atomic_torch_save


def average_checkpoints(paths, output, dtype=None):
    paths = [Path(p) for p in paths]
    if len(paths) < 2:
        raise ValueError("Need at least 2 checkpoints to average")
    base = torch.load(paths[-1], map_location="cpu", weights_only=True)
    if base.get("format") not in ("fongbe_zipformer_ctc_v1", "fongbe_ctc_v2"):
        raise ValueError(f"Unsupported checkpoint format in {paths[-1]}")
    keys = list(base["model"].keys())
    accum = {}
    for k, v in base["model"].items():
        accum[k] = v.float() if v.is_floating_point() else v.clone()
    for p in paths[:-1]:
        pl = torch.load(p, map_location="cpu", weights_only=True)
        if pl.get("format") != base.get("format") or list(pl["model"].keys()) != keys:
            raise ValueError(f"Incompatible checkpoint {p}")
        for k in keys:
            v = pl["model"][k]
            if v.is_floating_point():
                accum[k].add_(v.float())
    n = float(len(paths))
    out_dtype = {"fp32": torch.float32, "fp16": torch.float16}.get(dtype) if dtype else None
    averaged = {}
    for k, v in base["model"].items():
        if v.is_floating_point():
            target = out_dtype or v.dtype
            averaged[k] = (accum[k] / n).to(target)
        else:
            averaged[k] = v.clone()
    base["model"] = averaged
    base["averaged_from"] = [str(p.name) for p in paths]
    if dtype:
        base["dtype"] = dtype
    atomic_torch_save(output, base)
    return output


def main():
    p = argparse.ArgumentParser(description="Average exported CTC checkpoints into one SWA/Soup model.pt")
    p.add_argument("--inputs", nargs="+", required=True, help="List of exported .pt checkpoints")
    p.add_argument("--output", required=True, help="Output .pt path")
    p.add_argument("--dtype", choices=["fp32", "fp16"], default=None, help="Optional export dtype override")
    a = p.parse_args()
    out = average_checkpoints(a.inputs, a.output, dtype=a.dtype)
    print(f"Averaged {len(a.inputs)} checkpoints -> {out} ({Path(out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
