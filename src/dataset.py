"""WAV -> deterministic Kaldi-compatible 80-bin fbank; train augmentation stays in main process."""
import functools
import math
import random
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from src.common import atomic_json, json_hash


def feature_type(feature_cfg):
    return feature_cfg.get("type", "kaldi_fbank")


def output_frames(n_samples, feature_cfg, model_cfg=None):
    """Encoder output frames for CTC feasibility (host-side, no model needed)."""
    if feature_type(feature_cfg) == "w2vbert":
        from src.features import stacked_frames
        frames = stacked_frames(n_samples)
        if model_cfg is not None and model_cfg.get("add_adapter"):
            kernel, stride = model_cfg.get("adapter_kernel_size", 3), model_cfg.get("adapter_stride", 2)
            for _ in range(model_cfg.get("num_adapter_layers", 1)):
                frames = (frames + 2 * (kernel // 2) - kernel) // stride + 1
        return max(0, frames)
    sr = feature_cfg["sample_rate"]
    window = round(feature_cfg["frame_length"] * sr / 1000)
    shift = round(feature_cfg["frame_shift"] * sr / 1000)
    frames = max(0, (n_samples - window) // shift + 1)
    return max(0, (((frames - 7) // 2) + 1) // 2)


def preflight(rows, root, tokenizer, features, training, report, model_cfg=None, max_speed=1.0):
    kept, rejected = [], []
    seen = set()
    for row in tqdm(rows, desc="Audio preflight", leave=False):
        if row["id"] in seen:
            raise ValueError(f"Duplicate ID: {row['id']}")
        seen.add(row["id"])
        p = (root / row["audio_path"]).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError(f"Unsafe path: {p}")
        info = sf.info(p)  # missing/corrupt is an error, never silent subset training
        if info.samplerate != features["sample_rate"] or info.channels != 1 or info.frames <= 0:
            raise ValueError(f"Expected nonempty mono 16kHz: {p}, {info}")
        if abs(info.duration - float(row["duration"])) > 0.1:
            raise ValueError(f"Duration metadata differs from audio: {p}")
        labels = tokenizer.encode(row["transcription"])
        if not labels:
            raise ValueError(f"Empty target: {row['id']}")
        eff_frames = int(info.frames / max_speed) - 16 if (training and max_speed > 1.0) else info.frames
        feasible = output_frames(eff_frames, features, model_cfg) >= tokenizer.minimum_ctc_frames(labels)
        if training and not feasible:
            rejected.append({"id": row["id"], "reason": "ctc_infeasible"})
        else:
            kept.append(row)
    if not kept:
        raise ValueError("No usable rows")
    atomic_json(report, {"input": len(rows), "kept": len(kept), "rejected": rejected,
                         "kept_ids_sha256": json_hash([r["id"] for r in kept]),
                         "checks": "headers/duration/paths/CTC; no full audio-content deduplication"})
    return kept


def load_features(path, cfg, speed=1.0):
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != cfg["sample_rate"] or wave.shape[1] != 1:
        raise ValueError(f"Expected mono {cfg['sample_rate']}Hz audio: {path}")
    w = wave[:, 0]
    if speed != 1.0:
        t = torch.from_numpy(w.copy()).unsqueeze(0)
        new_freq = int(round(sr / float(speed)))
        t = torchaudio.functional.resample(t, orig_freq=sr, new_freq=new_freq)
        w = t.squeeze(0).numpy()
    if feature_type(cfg) == "w2vbert":
        from src.features import w2vbert_features
        if not np.isfinite(w).all() or w.shape[0] < 2 * 400:
            raise ValueError(f"Invalid or too short waveform: {path}")
        return w2vbert_features(w, cfg.get("implementation", "hf"))
    x = torch.from_numpy(w.copy()).unsqueeze(0) * 32768.0
    if not torch.isfinite(x).all() or x.shape[1] < int(sr * cfg["frame_length"] / 1000):
        raise ValueError(f"Invalid or too short waveform: {path}")
    fb = torchaudio.compliance.kaldi.fbank(
        x, sample_frequency=sr, num_mel_bins=cfg["num_mel_bins"],
        frame_length=cfg["frame_length"], frame_shift=cfg["frame_shift"],
        dither=cfg["dither"], snip_edges=cfg["snip_edges"],
        high_freq=cfg["high_freq"], energy_floor=0.0,
    )
    if cfg.get("cmvn", False):
        fb = (fb - fb.mean(0, keepdim=True)) / fb.std(0, unbiased=False, keepdim=True).clamp_min(1e-5)
    return fb


class SpeechDataset(Dataset):
    def __init__(self, rows, root, tokenizer, features, speed_perturb=None):
        self.rows, self.root, self.tokenizer, self.features = rows, Path(root), tokenizer, features
        self.speed_perturb = [float(s) for s in speed_perturb] if speed_perturb else None
        # Padded frames are masked (w2v-BERT attention mask) or use 0.0 (CMVN) / log-floor (raw fbank).
        self.pad_value = 0.0 if (feature_type(features) == "w2vbert" or features.get("cmvn", False)) else math.log(1e-10)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        labels = self.tokenizer.encode(row["transcription"]) if "transcription" in row else []
        speed = random.choice(self.speed_perturb) if self.speed_perturb else 1.0
        return {"id": row["id"], "reference": row.get("transcription", ""),
                "features": load_features(self.root / row["audio_path"], self.features, speed=speed),
                "labels": torch.tensor(labels, dtype=torch.long)}


def collate(items, pad_value=math.log(1e-10)):
    feats = [x["features"] for x in items]
    labels = [x["labels"] for x in items]
    return {
        "ids": [x["id"] for x in items],
        "references": [x["reference"] for x in items],
        "features": pad_sequence(feats, batch_first=True, padding_value=pad_value),
        "feature_lengths": torch.tensor([len(x) for x in feats], dtype=torch.long),
        "labels": torch.cat(labels),
        "label_lengths": torch.tensor([len(x) for x in labels], dtype=torch.long),
        "minimum_lengths": torch.tensor([len(x) + int((x[1:] == x[:-1]).sum()) for x in labels]),
    }


def duration_steps(rows, max_seconds, max_utterances, bucket_size, seed, epoch, world_size):
    """icefall-style duration batching. Each microbatch satisfies
    (longest duration x count) <= max_seconds (padding-aware) and count <= max_utterances.
    Returns global steps, each a list of `world_size` disjoint microbatches (one per rank).
    Every row appears exactly once per epoch; order is reproducible from (seed, epoch)."""
    durations = [float(r["duration"]) for r in rows]
    if not rows or max(durations) > max_seconds:
        raise ValueError("Every utterance must fit max_seconds")
    if len(rows) < world_size or max_utterances < 1 or bucket_size < 1:
        raise ValueError("Invalid duration-batching configuration")
    rng = random.Random(seed + epoch)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    micro = []
    for start in range(0, len(indices), bucket_size):
        current = []
        for i in sorted(indices[start:start + bucket_size], key=lambda j: durations[j]):
            # Ascending order: the new item is the longest, so it sets the padded length.
            if current and (durations[i] * (len(current) + 1) > max_seconds or len(current) >= max_utterances):
                micro.append(current)
                current = []
            current.append(i)
        micro.append(current)
    while len(micro) % world_size:  # split the largest microbatch; no duplicated or dropped rows
        k = max(range(len(micro)), key=lambda j: len(micro[j]))
        if len(micro[k]) < 2:
            raise ValueError("Cannot balance microbatches across ranks")
        half = len(micro[k]) // 2
        micro.append(micro[k][half:])
        micro[k] = micro[k][:half]
    rng.shuffle(micro)
    return [micro[i:i + world_size] for i in range(0, len(micro), world_size)]


def worker_init(_):
    torch.set_num_threads(1)


def make_loader(dataset, batches, workers, seed):
    # Separate generator prevents worker creation consuming model's RNG at resume.
    generator = torch.Generator().manual_seed(seed)
    pad_value = getattr(dataset, "pad_value", math.log(1e-10))
    return DataLoader(dataset, batch_sampler=batches, collate_fn=functools.partial(collate, pad_value=pad_value),
                      num_workers=workers, worker_init_fn=worker_init,
                      generator=generator, pin_memory=torch.cuda.is_available(),
                      **({"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}))


def specaugment(x, lengths, cfg):
    x = x.clone()
    for b, length in enumerate(lengths.tolist()):
        for _ in range(cfg["frequency_masks"]):
            width = int(torch.randint(min(cfg["frequency_width"], x.size(2)) + 1, ()).item())
            start = int(torch.randint(x.size(2) - width + 1, ()).item())
            x[b, :length, start:start + width] = 0
        max_width = min(cfg["time_width"], int(length * cfg["max_time_fraction"]))
        for _ in range(cfg["time_masks"]):
            width = int(torch.randint(max_width + 1, ()).item())
            start = int(torch.randint(length - width + 1, ()).item())
            x[b, start:start + width] = 0
    return x
