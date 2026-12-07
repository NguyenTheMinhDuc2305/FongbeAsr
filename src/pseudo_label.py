"""Fast multi-GPU FP16 batched pseudo-labeling for Train_uncertain with segmental-WER & confidence metrics."""
import argparse
import functools
import json
from pathlib import Path
import time
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from tqdm import tqdm
from data.syllabify import syllables
from src.checkpoint import load_inference
from src.common import atomic_json, project_path, read_csv, write_csv
from src.dataset import SpeechDataset, collate


def _edit_distance(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def segmental_wer(ref, hyp):
    ref_seg = [base for base, _ in syllables(ref or "")]
    hyp_seg = [base for base, _ in syllables(hyp or "")]
    if not ref_seg:
        return 1.0 if hyp_seg else 0.0
    return _edit_distance(ref_seg, hyp_seg) / float(len(ref_seg))


def _worker(rank, world_size, checkpoint, shard_rows, root, batch_size, num_workers, out_part):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    model, tokenizer, features = load_inference(checkpoint, device)
    model.eval()
    # Sort descending by duration for optimal packing and early OOM detection
    ordered = sorted(shard_rows, key=lambda r: float(r.get("duration") or 0.0), reverse=True)
    # Strip transcription so SpeechDataset doesn't fail on OOV/empty original labels if any
    ds_rows = [{k: v for k, v in r.items() if k != "transcription"} for r in ordered]
    orig_by_id = {r["id"]: r for r in ordered}
    ds = SpeechDataset(ds_rows, root, tokenizer, features)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=functools.partial(collate, pad_value=ds.pad_value),
        pin_memory=(device.type == "cuda"),
    )
    results = []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        iterator = tqdm(loader, desc=f"GPU{rank}", position=rank) if rank == 0 else loader
        for batch in iterator:
            x = batch["features"].to(device, non_blocking=True)
            lengths = batch["feature_lengths"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                log_probs, out_lengths = model(x, lengths)
            max_lp, preds = log_probs.max(dim=-1)
            max_lp = max_lp.float().cpu()
            preds = preds.cpu()
            out_lengths = out_lengths.cpu().tolist()
            for idx, uid in enumerate(batch["ids"]):
                L = int(out_lengths[idx])
                seq = preds[idx, :L].tolist()
                lp = max_lp[idx, :L]
                non_blank = [i for i, tok in enumerate(seq) if tok != tokenizer.blank_id]
                mean_lp = float(lp[non_blank].mean().item()) if non_blank else float(lp.mean().item())
                pred_text = tokenizer.decode(seq)
                orig = orig_by_id[uid]
                orig_text = orig.get("transcription", "")
                swer = segmental_wer(orig_text, pred_text)
                results.append({
                    "id": uid,
                    "audio_path": orig["audio_path"],
                    "source": orig.get("source", "uncertain"),
                    "duration": orig.get("duration", ""),
                    "orig_transcription": orig_text,
                    "pred_transcription": pred_text,
                    "seg_wer": round(swer, 4),
                    "mean_logprob": round(mean_lp, 4),
                })
    write_csv(out_part, results, [
        "id", "audio_path", "source", "duration",
        "orig_transcription", "pred_transcription", "seg_wer", "mean_logprob",
    ])


def run_pseudo_label(checkpoint, csv_path, root, output, source_filter="uncertain",
                     max_duration=20.0, batch_size=16, num_workers=2):
    t0 = time.perf_counter()
    rows = read_csv(csv_path)
    if source_filter:
        rows = [r for r in rows if r.get("source") == source_filter]
    if max_duration:
        rows = [r for r in rows if float(r.get("duration") or 0.0) <= float(max_duration)]
    if not rows:
        raise ValueError("No rows selected for pseudo-labeling")
    world_size = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Interleaved sharding by duration so both GPUs get identical total audio seconds
    rows_sorted = sorted(rows, key=lambda r: float(r.get("duration") or 0.0), reverse=True)
    shards = [rows_sorted[i::world_size] for i in range(world_size)]
    part_paths = [out_path.with_name(f"{out_path.stem}.rank{r}.csv") for r in range(world_size)]
    print(f"Pseudo-labeling {len(rows)} utterances across {world_size} device(s), batch_size={batch_size}...", flush=True)
    if world_size == 1:
        _worker(0, 1, checkpoint, shards[0], root, batch_size, num_workers, part_paths[0])
    else:
        ctx = mp.get_context("spawn")
        procs = []
        for r in range(world_size):
            p = ctx.Process(target=_worker, args=(r, world_size, checkpoint, shards[r], root, batch_size, num_workers, part_paths[r]))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Pseudo-label worker exited with code {p.exitcode}")
    merged = []
    for pp in part_paths:
        merged.extend(read_csv(pp))
        pp.unlink(missing_ok=True)
    # Restore original CSV order
    order = {r["id"]: i for i, r in enumerate(rows)}
    merged.sort(key=lambda r: order[r["id"]])
    fields = ["id", "audio_path", "source", "duration",
              "orig_transcription", "pred_transcription", "seg_wer", "mean_logprob"]
    write_csv(out_path, merged, fields)
    elapsed = time.perf_counter() - t0
    summary = {
        "total": len(merged),
        "empty": sum(not r["pred_transcription"].strip() for r in merged),
        "elapsed_s": round(elapsed, 1),
        "world_size": world_size,
        "kept_seg_wer_le_0.10": sum(float(r["seg_wer"]) <= 0.10 and r["pred_transcription"].strip() != "" for r in merged),
        "kept_seg_wer_le_0.15": sum(float(r["seg_wer"]) <= 0.15 and r["pred_transcription"].strip() != "" for r in merged),
        "kept_seg_wer_le_0.20": sum(float(r["seg_wer"]) <= 0.20 and r["pred_transcription"].strip() != "" for r in merged),
        "kept_seg_wer_le_0.30": sum(float(r["seg_wer"]) <= 0.30 and r["pred_transcription"].strip() != "" for r in merged),
        "hours_seg_wer_le_0.20": round(sum(float(r["duration"]) for r in merged if float(r["seg_wer"]) <= 0.20 and r["pred_transcription"].strip()) / 3600, 2),
        "hours_seg_wer_le_0.30": round(sum(float(r["duration"]) for r in merged if float(r["seg_wer"]) <= 0.30 and r["pred_transcription"].strip()) / 3600, 2),
    }
    atomic_json(out_path.with_suffix(".report.json"), summary)
    print("Pseudo-labeling complete:", json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--csv", default="data/splits/all_labels_valspk_jdg_v1/train.csv")
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source", default="uncertain")
    p.add_argument("--max-duration", type=float, default=20.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    a = p.parse_args()
    run_pseudo_label(a.checkpoint, project_path(a.csv), a.root, a.output,
                     source_filter=a.source, max_duration=a.max_duration,
                     batch_size=a.batch_size, num_workers=a.num_workers)


if __name__ == "__main__":
    main()
