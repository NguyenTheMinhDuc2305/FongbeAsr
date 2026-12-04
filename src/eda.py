#!/usr/bin/env python3
"""Comprehensive EDA script for Frugal Tonal ASR Challenge for Fongbe.

Generates statistical summaries (docs/eda_stats.json) and 12 visualizations
in docs/figures/ directly from the CSV files and .tar WAV archives.
"""
from __future__ import annotations

import collections
import io
import json
import math
import os
import re
import struct
import sys
import tarfile
import unicodedata
import wave
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(DATA_DIR))
from syllabify import syllabify, syllables, normalize, TONES, LOOK_ALIKES  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
PALETTE = {
    "reliable_train": "#2b6cb0",
    "reliable_val": "#63b3ed",
    "uncertain_p1": "#dd6b20",
    "uncertain_p2": "#ed8936",
    "uncertain_p3": "#f6ad55",
    "religious": "#805ad5",
    "test": "#2f855a",
}


def read_wav_header_info(raw_bytes: bytes) -> dict:
    """Parse WAV header and compute basic acoustic features from PCM16 audio."""
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        pcm = wf.readframes(n_frames)
    duration = n_frames / float(framerate) if framerate > 0 else 0.0
    if sampwidth == 2 and len(pcm) >= 2:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)
    else:
        samples = np.zeros(1, dtype=np.float32)

    rms = float(np.sqrt(np.mean(samples ** 2)) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    clip_ratio = float(np.mean(np.abs(samples) >= 0.99)) if len(samples) else 0.0

    # Frame-level energy (20ms frames) for silence ratio & SNR proxy
    frame_len = max(1, int(0.02 * framerate))
    n_fr = len(samples) // frame_len
    if n_fr >= 5:
        frames = samples[: n_fr * frame_len].reshape(n_fr, frame_len)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms)
        silence_ratio = float(np.mean(frame_db < -40.0))
        snr_proxy = float(np.percentile(frame_db, 90) - np.percentile(frame_db, 10))
        # Leading / trailing silence
        non_silent = np.where(frame_db >= -40.0)[0]
        if len(non_silent) > 0:
            lead_sil = float(non_silent[0] * 0.02)
            trail_sil = float((n_fr - 1 - non_silent[-1]) * 0.02)
        else:
            lead_sil, trail_sil = duration, 0.0
    else:
        silence_ratio, snr_proxy, lead_sil, trail_sil = 0.0, 0.0, 0.0, 0.0

    return {
        "n_channels": n_channels,
        "sampwidth": sampwidth,
        "framerate": framerate,
        "wav_duration": duration,
        "rms_db": rms_db,
        "peak": peak,
        "clip_ratio": clip_ratio,
        "silence_ratio": silence_ratio,
        "snr_proxy": snr_proxy,
        "lead_sil": lead_sil,
        "trail_sil": trail_sil,
    }


def scan_test_tar_headers() -> tuple[dict[str, float], list[dict], list[tuple[str, bytes]]]:
    """Read ALL test WAV durations from tar headers and sample 600 test waveforms."""
    durations: dict[str, float] = {}
    sampled_stats: list[dict] = []
    spec_samples: list[tuple[str, bytes]] = []

    tar_files = sorted(DATA_DIR.glob("audio_test_*.tar"))
    idx = 0
    for tf_path in tar_files:
        with tarfile.open(tf_path, "r") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".wav"):
                    continue
                # Fast exact duration for 16kHz 16-bit mono WAV, verified on sampled files
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                if idx % 15 == 0:
                    raw = fobj.read()
                    info = read_wav_header_info(raw)
                    durations[member.name] = info["wav_duration"]
                    info["audio_path"] = member.name
                    info["split"] = "test"
                    sampled_stats.append(info)
                    if len(spec_samples) < 2 and 3.0 <= info["wav_duration"] <= 7.0:
                        spec_samples.append((member.name, raw))
                else:
                    header = fobj.read(44)
                    if len(header) >= 44 and header[:4] == b"RIFF":
                        # Parse data chunk or approximate from file size
                        sr = struct.unpack("<I", header[24:28])[0]
                        nch = struct.unpack("<H", header[22:24])[0]
                        bps = struct.unpack("<H", header[34:36])[0]
                        bytes_per_sec = sr * nch * (bps // 8)
                        durations[member.name] = max(0.0, (member.size - 44) / float(bytes_per_sec)) if bytes_per_sec else 0.0
                    else:
                        durations[member.name] = max(0.0, (member.size - 44) / 32000.0)
                idx += 1
    return durations, sampled_stats, spec_samples


def sample_train_tar_audio(
    pattern: str,
    split_name: str,
    path_to_subsplit: dict[str, str],
    path_to_csv_dur: dict[str, float],
    max_per_tar: int = 120,
) -> tuple[list[dict], list[tuple[str, bytes]]]:
    """Sample audio files from training tar archives for acoustic profiling."""
    stats: list[dict] = []
    spec_samples: list[tuple[str, bytes]] = []
    tar_files = sorted(DATA_DIR.glob(pattern))
    for tf_path in tar_files:
        with tarfile.open(tf_path, "r") as tf:
            wav_members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".wav")]
            if not wav_members:
                continue
            step = max(1, len(wav_members) // max_per_tar)
            for m in wav_members[::step][:max_per_tar]:
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                raw = fobj.read()
                info = read_wav_header_info(raw)
                info["audio_path"] = m.name
                info["split"] = path_to_subsplit.get(m.name, split_name)
                info["csv_duration"] = path_to_csv_dur.get(m.name, np.nan)
                stats.append(info)
                if len(spec_samples) < 2 and 3.0 <= info["wav_duration"] <= 7.0:
                    spec_samples.append((m.name, raw))
    return stats, spec_samples


def analyze_text_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute syllable, word, char, and tone statistics per utterance."""
    n = len(df)
    n_chars = np.zeros(n, dtype=np.int32)
    n_words = np.zeros(n, dtype=np.int32)
    n_sylls = np.zeros(n, dtype=np.int32)
    n_high = np.zeros(n, dtype=np.int32)
    n_low = np.zeros(n, dtype=np.int32)
    n_rising = np.zeros(n, dtype=np.int32)
    n_falling = np.zeros(n, dtype=np.int32)
    n_mid = np.zeros(n, dtype=np.int32)
    n_unmarked = np.zeros(n, dtype=np.int32)
    n_compound = np.zeros(n, dtype=np.int32)

    has_digit = np.zeros(n, dtype=bool)
    has_punct = np.zeros(n, dtype=bool)
    has_quote = np.zeros(n, dtype=bool)
    has_apostrophe = np.zeros(n, dtype=bool)
    has_newline = np.zeros(n, dtype=bool)
    has_lookalike = np.zeros(n, dtype=bool)

    syll_strings = []
    lookalike_set = set(LOOK_ALIKES.keys())
    punct_re = re.compile(r"[.,!?;:()\[\]{}\-—–/]")

    for i, raw in enumerate(df["transcription"].fillna("").astype(str)):
        n_chars[i] = len(raw)
        n_words[i] = len(raw.split())
        if any(c.isdigit() for c in raw):
            has_digit[i] = True
        if punct_re.search(raw):
            has_punct[i] = True
        if '"' in raw or "“" in raw or "”" in raw or "«" in raw or "»" in raw:
            has_quote[i] = True
        if "'" in raw or "’" in raw or "‘" in raw:
            has_apostrophe[i] = True
        if "\n" in raw or "\r" in raw:
            has_newline[i] = True
        if any(c in lookalike_set for c in raw):
            has_lookalike[i] = True

        syls = syllables(raw)
        n_sylls[i] = len(syls)
        toks = []
        for base, tone in syls:
            if not tone:
                n_unmarked[i] += 1
            elif len(tone) > 1:
                n_compound[i] += 1
            else:
                if tone == "́":
                    n_high[i] += 1
                elif tone == "̀":
                    n_low[i] += 1
                elif tone == "̌":
                    n_rising[i] += 1
                elif tone == "̂":
                    n_falling[i] += 1
                elif tone == "̄":
                    n_mid[i] += 1
            tone_digits = "".join(
                {"́": "1", "̀": "2", "̌": "3", "̂": "4", "̄": "5"}[t] for t in tone
            )
            toks.append(unicodedata.normalize("NFC", base) + tone_digits)
        syll_strings.append(" ".join(toks))

    out = df.copy()
    out["n_chars"] = n_chars
    out["n_words"] = n_words
    out["n_sylls"] = n_sylls
    out["n_high"] = n_high
    out["n_low"] = n_low
    out["n_rising"] = n_rising
    out["n_falling"] = n_falling
    out["n_mid"] = n_mid
    out["n_unmarked"] = n_unmarked
    out["n_compound"] = n_compound
    out["n_toned"] = n_sylls - n_unmarked
    out["tone_ratio"] = np.where(n_sylls > 0, (n_sylls - n_unmarked) / n_sylls, np.nan)
    out["syll_per_sec"] = np.where(out["duration"] > 0, n_sylls / out["duration"], np.nan)
    out["has_digit"] = has_digit
    out["has_punct"] = has_punct
    out["has_quote"] = has_quote
    out["has_apostrophe"] = has_apostrophe
    out["has_newline"] = has_newline
    out["has_lookalike"] = has_lookalike
    out["syllabified"] = syll_strings
    return out


def main() -> None:
    print("Loading CSVs...")
    rel = pd.read_csv(DATA_DIR / "Train_reliable.csv")
    unc = pd.read_csv(DATA_DIR / "Train_uncertain.csv")
    bib = pd.read_csv(DATA_DIR / "Train_religious.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")
    sub = pd.read_csv(DATA_DIR / "SampleSubmission.csv")

    rel["subsplit"] = np.where(rel["recommended_validation"] == 1, "reliable_val", "reliable_train")
    unc["subsplit"] = "uncertain_" + unc["protocol"].fillna("unknown").astype(str)
    bib["subsplit"] = "religious"

    print("Analyzing text & syllables...")
    rel = analyze_text_df(rel)
    unc = analyze_text_df(unc)
    bib = analyze_text_df(bib)

    print("Scanning ALL test WAV headers & sampling waveforms...")
    test_durs, test_audio_stats, test_specs = scan_test_tar_headers()
    test["duration"] = test["audio_path"].map(test_durs)
    test["subsplit"] = "test"

    # Build lookup dicts for train audio sampling
    all_train = pd.concat(
        [
            rel[["id", "audio_path", "transcription", "speaker_id", "duration", "subsplit", "n_chars", "n_words", "n_sylls", "n_high", "n_low", "n_rising", "n_falling", "n_mid", "n_unmarked", "n_compound", "n_toned", "tone_ratio", "syll_per_sec", "has_digit", "has_punct", "has_quote", "has_apostrophe", "has_newline", "has_lookalike", "syllabified"]],
            unc[["id", "audio_path", "transcription", "speaker_id", "duration", "subsplit", "n_chars", "n_words", "n_sylls", "n_high", "n_low", "n_rising", "n_falling", "n_mid", "n_unmarked", "n_compound", "n_toned", "tone_ratio", "syll_per_sec", "has_digit", "has_punct", "has_quote", "has_apostrophe", "has_newline", "has_lookalike", "syllabified"]],
            bib[["id", "audio_path", "transcription", "speaker_id", "duration", "subsplit", "n_chars", "n_words", "n_sylls", "n_high", "n_low", "n_rising", "n_falling", "n_mid", "n_unmarked", "n_compound", "n_toned", "tone_ratio", "syll_per_sec", "has_digit", "has_punct", "has_quote", "has_apostrophe", "has_newline", "has_lookalike", "syllabified"]],
        ],
        ignore_index=True,
    )
    path_to_sub = dict(zip(all_train["audio_path"], all_train["subsplit"]))
    path_to_dur = dict(zip(all_train["audio_path"], all_train["duration"]))
    path_to_syll = dict(zip(all_train["audio_path"], all_train["syllabified"]))

    print("Sampling train WAVs from tar archives...")
    rel_audio, rel_specs = sample_train_tar_audio("audio_train_reliable_*.tar", "reliable_train", path_to_sub, path_to_dur, max_per_tar=100)
    unc_audio, unc_specs = sample_train_tar_audio("audio_train_uncertain_*.tar", "uncertain_p1", path_to_sub, path_to_dur, max_per_tar=60)
    bib_audio, bib_specs = sample_train_tar_audio("audio_train_religious_*.tar", "religious", path_to_sub, path_to_dur, max_per_tar=150)

    audio_df = pd.DataFrame(rel_audio + unc_audio + bib_audio + test_audio_stats)
    audio_df["dur_diff"] = audio_df["wav_duration"] - audio_df["csv_duration"]

    # Collect stats dictionary
    split_order = ["reliable_train", "reliable_val", "uncertain_p1", "uncertain_p2", "uncertain_p3", "religious", "test"]
    train_order = ["reliable_train", "reliable_val", "uncertain_p1", "uncertain_p2", "uncertain_p3", "religious"]
    split_labels = {
        "reliable_train": "Reliable (Train)",
        "reliable_val": "Reliable (Val)",
        "uncertain_p1": "Uncertain (p1)",
        "uncertain_p2": "Uncertain (p2)",
        "uncertain_p3": "Uncertain (p3)",
        "religious": "Religious (Bible)",
        "test": "Test",
    }

    all_dur = pd.concat([all_train[["id", "subsplit", "duration"]], test[["id", "subsplit", "duration"]]], ignore_index=True)

    summary = {"splits": {}, "global": {}, "speakers": {}, "vocab": {}, "audio": {}, "anomalies": {}}

    for s in split_order:
        sub_d = all_dur[all_dur["subsplit"] == s]["duration"].dropna()
        d_info = {
            "utterances": int(len(sub_d)),
            "hours": round(float(sub_d.sum() / 3600.0), 3),
            "dur_mean": round(float(sub_d.mean()), 3),
            "dur_std": round(float(sub_d.std()), 3),
            "dur_min": round(float(sub_d.min()), 3),
            "dur_p05": round(float(sub_d.quantile(0.05)), 3),
            "dur_p25": round(float(sub_d.quantile(0.25)), 3),
            "dur_p50": round(float(sub_d.quantile(0.50)), 3),
            "dur_p75": round(float(sub_d.quantile(0.75)), 3),
            "dur_p95": round(float(sub_d.quantile(0.95)), 3),
            "dur_p99": round(float(sub_d.quantile(0.99)), 3),
            "dur_max": round(float(sub_d.max()), 3),
            "lt_1s": int((sub_d < 1.0).sum()),
            "gt_15s": int((sub_d > 15.0).sum()),
            "gt_20s": int((sub_d > 20.0).sum()),
            "gt_30s": int((sub_d > 30.0).sum()),
        }
        if s != "test":
            sub_t = all_train[all_train["subsplit"] == s]
            tot_syl = int(sub_t["n_sylls"].sum())
            d_info.update({
                "n_speakers": int(sub_t["speaker_id"].nunique()),
                "null_transcriptions": int(sub_t["transcription"].isna().sum()),
                "empty_after_syllabify": int((sub_t["n_sylls"] == 0).sum()),
                "total_syllables": tot_syl,
                "syll_mean": round(float(sub_t["n_sylls"].mean()), 2),
                "syll_p50": round(float(sub_t["n_sylls"].median()), 2),
                "syll_p95": round(float(sub_t["n_sylls"].quantile(0.95)), 2),
                "syll_max": int(sub_t["n_sylls"].max()),
                "sps_mean": round(float(sub_t["syll_per_sec"].mean()), 2),
                "sps_p50": round(float(sub_t["syll_per_sec"].median()), 2),
                "sps_p01": round(float(sub_t["syll_per_sec"].quantile(0.01)), 2),
                "sps_p99": round(float(sub_t["syll_per_sec"].quantile(0.99)), 2),
                "tone_pct_high": round(100.0 * sub_t["n_high"].sum() / max(1, tot_syl), 2),
                "tone_pct_low": round(100.0 * sub_t["n_low"].sum() / max(1, tot_syl), 2),
                "tone_pct_rising": round(100.0 * sub_t["n_rising"].sum() / max(1, tot_syl), 2),
                "tone_pct_falling": round(100.0 * sub_t["n_falling"].sum() / max(1, tot_syl), 2),
                "tone_pct_mid": round(100.0 * sub_t["n_mid"].sum() / max(1, tot_syl), 2),
                "tone_pct_unmarked": round(100.0 * sub_t["n_unmarked"].sum() / max(1, tot_syl), 2),
                "tone_pct_compound": round(100.0 * sub_t["n_compound"].sum() / max(1, tot_syl), 2),
                "tone_pct_any": round(100.0 * sub_t["n_toned"].sum() / max(1, tot_syl), 2),
                "zero_tone_utts_pct": round(100.0 * (sub_t["n_toned"] == 0).mean(), 2),
                "unique_syll_transcriptions": int(sub_t["syllabified"].nunique()),
                "dup_transcriptions_pct": round(100.0 * (1.0 - sub_t["syllabified"].nunique() / max(1, len(sub_t))), 2),
            })
        summary["splits"][s] = d_info

    # Global stats
    summary["global"] = {
        "train_total_utterances": int(len(all_train)),
        "train_total_hours": round(float(all_train["duration"].sum() / 3600.0), 3),
        "test_total_utterances": int(len(test)),
        "test_total_hours": round(float(test["duration"].sum() / 3600.0), 3),
        "sample_sub_rows": int(len(sub)),
        "test_ids_match_sub": bool((test["id"].values == sub["ID"].values).all()),
        "test_missing_wav": int(test["duration"].isna().sum()),
        "total_unique_speakers_train": int(all_train["speaker_id"].nunique()),
    }

    # Speaker overlap matrix
    spk_sets = {s: set(all_train[all_train["subsplit"] == s]["speaker_id"].dropna()) for s in train_order}
    overlap = {}
    for s1 in train_order:
        overlap[s1] = {s2: len(spk_sets[s1] & spk_sets[s2]) for s2 in train_order}
    summary["speakers"]["overlap"] = overlap

    # Vocab & OOV analysis
    def get_token_counts(series: pd.Series) -> collections.Counter:
        c = collections.Counter()
        for s in series:
            if s:
                c.update(s.split())
        return c

    rel_tr_toks = get_token_counts(all_train[all_train["subsplit"] == "reliable_train"]["syllabified"])
    rel_va_toks = get_token_counts(all_train[all_train["subsplit"] == "reliable_val"]["syllabified"])
    unc_toks = get_token_counts(unc["syllabified"])
    bib_toks = get_token_counts(bib["syllabified"])
    all_toks = rel_tr_toks + rel_va_toks + unc_toks + bib_toks

    def strip_digits(tok: str) -> str:
        return re.sub(r"[0-9]", "", tok)

    all_base_toks = collections.Counter()
    for k, v in all_toks.items():
        all_base_toks[strip_digits(k)] += v

    raw_words_all = collections.Counter()
    for s in all_train["transcription"].fillna(""):
        raw_words_all.update(s.lower().split())

    val_tot = sum(rel_va_toks.values())
    val_oov_vs_reltr = sum(v for k, v in rel_va_toks.items() if k not in rel_tr_toks)
    val_oov_vs_all = sum(v for k, v in rel_va_toks.items() if k not in (rel_tr_toks + unc_toks + bib_toks))
    bib_tot = sum(bib_toks.values())
    bib_oov_vs_reltr = sum(v for k, v in bib_toks.items() if k not in rel_tr_toks)

    summary["vocab"] = {
        "raw_words_unique": len(raw_words_all),
        "syllabified_unique_all": len(all_toks),
        "base_syllables_unique_all": len(all_base_toks),
        "reliable_train_unique_syll": len(rel_tr_toks),
        "reliable_val_unique_syll": len(rel_va_toks),
        "religious_unique_syll": len(bib_toks),
        "val_oov_rate_vs_rel_train_pct": round(100.0 * val_oov_vs_reltr / max(1, val_tot), 3),
        "val_oov_rate_vs_all_other_pct": round(100.0 * val_oov_vs_all / max(1, val_tot), 3),
        "religious_oov_rate_vs_rel_train_pct": round(100.0 * bib_oov_vs_reltr / max(1, bib_tot), 3),
        "top_25_syllables": all_toks.most_common(25),
    }

    # Text overlap between splits
    rel_tr_sents = set(all_train[all_train["subsplit"] == "reliable_train"]["syllabified"]) - {""}
    rel_va_sents = set(all_train[all_train["subsplit"] == "reliable_val"]["syllabified"]) - {""}
    unc_sents = set(unc["syllabified"]) - {""}
    bib_sents = set(bib["syllabified"]) - {""}
    summary["text_overlap"] = {
        "rel_val_utts_in_rel_train": int(all_train[all_train["subsplit"] == "reliable_val"]["syllabified"].isin(rel_tr_sents).sum()),
        "rel_val_utts_in_uncertain": int(all_train[all_train["subsplit"] == "reliable_val"]["syllabified"].isin(unc_sents).sum()),
        "unc_utts_in_rel_train": int(unc["syllabified"].isin(rel_tr_sents).sum()),
        "bib_utts_in_rel_train": int(bib["syllabified"].isin(rel_tr_sents).sum()),
    }

    # Audio signal summary
    for s in split_order:
        adf = audio_df[audio_df["split"] == s]
        if len(adf) == 0:
            continue
        summary["audio"][s] = {
            "n_sampled": int(len(adf)),
            "sample_rates": adf["framerate"].value_counts().to_dict(),
            "channels": adf["n_channels"].value_counts().to_dict(),
            "rms_db_mean": round(float(adf["rms_db"].mean()), 2),
            "rms_db_std": round(float(adf["rms_db"].std()), 2),
            "rms_db_p50": round(float(adf["rms_db"].median()), 2),
            "clipped_files_pct": round(100.0 * (adf["clip_ratio"] > 0.001).mean(), 2),
            "silence_ratio_mean": round(float(adf["silence_ratio"].mean()), 3),
            "snr_proxy_mean": round(float(adf["snr_proxy"].mean()), 2),
            "max_abs_dur_diff": round(float(adf["dur_diff"].abs().max()), 4) if adf["dur_diff"].notna().any() else None,
        }

    # Religious book stats
    bib_books = bib.groupby("book").agg(
        utterances=("id", "count"),
        hours=("duration", lambda x: x.sum() / 3600.0),
        dur_median=("duration", "median"),
        sps_median=("syll_per_sec", "median"),
        tone_pct=("n_toned", lambda x: 100.0 * x.sum() / max(1, bib.loc[x.index, "n_sylls"].sum())),
    ).sort_values("hours", ascending=False)
    summary["religious_books"] = {
        "n_books": int(len(bib_books)),
        "top_10_books": bib_books.head(10).round(3).to_dict(orient="index"),
        "chapter_title_like_count": int(bib["transcription"].fillna("").str.match(r"^[A-ZÀ-ỹƐƆƉa-z]+\s+\d+$").sum()),
    }

    # Anomalies
    summary["anomalies"] = {
        "sps_gt_12_count": int((all_train["syll_per_sec"] > 12.0).sum()),
        "sps_lt_1_count": int((all_train["syll_per_sec"] < 1.0).sum()),
        "empty_syllabified_total": int((all_train["n_sylls"] == 0).sum()),
        "dur_lt_0_5s_train": int((all_train["duration"] < 0.5).sum()),
        "dur_lt_0_5s_test": int((test["duration"] < 0.5).sum()),
        "dur_gt_30s_train": int((all_train["duration"] > 30.0).sum()),
        "dur_gt_30s_test": int((test["duration"] > 30.0).sum()),
    }

    (ROOT / "docs" / "eda_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved docs/eda_stats.json")

    # =========================================================================
    # VISUALIZATIONS (12 figures)
    # =========================================================================
    print("Generating figures...")

    # --- Fig 01: Dataset Overview ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    labels = [split_labels[s] for s in split_order]
    colors = [PALETTE[s] for s in split_order]
    hours_vals = [summary["splits"][s]["hours"] for s in split_order]
    utt_vals = [summary["splits"][s]["utterances"] for s in split_order]

    bars1 = axes[0].barh(labels[::-1], hours_vals[::-1], color=colors[::-1], edgecolor="black", alpha=0.9)
    axes[0].set_title("Tổng thời lượng Audio theo từng tập (Giờ)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Thời lượng (giờ)")
    for b, v in zip(bars1, hours_vals[::-1]):
        axes[0].text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f} h", va="center", fontsize=10, fontweight="bold")
    axes[0].set_xlim(0, max(hours_vals) * 1.18)

    bars2 = axes[1].barh(labels[::-1], utt_vals[::-1], color=colors[::-1], edgecolor="black", alpha=0.9)
    axes[1].set_title("Số lượng câu nói (Utterances) theo từng tập", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Số lượng utterances")
    for b, v in zip(bars2, utt_vals[::-1]):
        axes[1].text(v + 800, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=10, fontweight="bold")
    axes[1].set_xlim(0, max(utt_vals) * 1.22)

    fig.suptitle("Tổng quan quy mô dữ liệu — Frugal Tonal ASR for Fongbe", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_dataset_overview.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 02: Duration Distributions ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for s in split_order:
        d = all_dur[all_dur["subsplit"] == s]["duration"].dropna()
        d_clip = d[d <= 25.0]
        sns.kdeplot(d_clip, ax=axes[0], label=f"{split_labels[s]} (med={d.median():.1f}s)", color=PALETTE[s], linewidth=2.2)
    axes[0].set_title("Phân phối thời lượng Audio (KDE, cắt tại 25s)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Thời lượng (giây)")
    axes[0].set_ylabel("Mật độ")
    axes[0].legend(fontsize=9)

    box_data = [all_dur[all_dur["subsplit"] == s]["duration"].dropna().values for s in split_order]
    bp = axes[1].boxplot(box_data, vert=False, patch_artist=True, showfliers=False, labels=labels)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    axes[1].set_title("Boxplot thời lượng Audio (ẩn outliers để dễ so sánh IQR)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Thời lượng (giây)")
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_duration_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 03: Test Set Deep-Dive (Duration, ID order, Acoustics vs Train) ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    test_sorted = test.copy()
    test_sorted["idx"] = np.arange(len(test_sorted))
    axes[0].hist(test_sorted["duration"].clip(upper=25), bins=60, color=PALETTE["test"], edgecolor="white", alpha=0.85)
    axes[0].axvline(test_sorted["duration"].median(), color="red", linestyle="--", label=f"Median={test_sorted['duration'].median():.2f}s")
    axes[0].axvline(test_sorted["duration"].mean(), color="orange", linestyle="--", label=f"Mean={test_sorted['duration'].mean():.2f}s")
    axes[0].set_title("Phân phối thời lượng tập Test (9,407 câu)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Thời lượng (giây)")
    axes[0].set_ylabel("Số lượng câu")
    axes[0].legend(fontsize=9)

    # Rolling mean of duration by test ID order (checks if General & Religious are shuffled or blocked)
    roll = test_sorted["duration"].rolling(200, min_periods=50).mean()
    axes[1].plot(test_sorted["idx"], roll, color=PALETTE["test"], linewidth=1.8)
    axes[1].axhline(rel["duration"].mean(), color=PALETTE["reliable_train"], linestyle="--", label=f"Mean Reliable ({rel['duration'].mean():.1f}s)")
    axes[1].axhline(bib["duration"].mean(), color=PALETTE["religious"], linestyle="--", label=f"Mean Religious ({bib['duration'].mean():.1f}s)")
    axes[1].set_title("Trung bình trượt thời lượng theo thứ tự ID Test (window=200)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Thứ tự dòng trong Test.csv")
    axes[1].set_ylabel("Thời lượng TB (giây)")
    axes[1].legend(fontsize=8.5)

    # RMS loudness KDE: Test vs Reliable vs Religious
    for s, lbl in [("reliable_train", "Reliable"), ("religious", "Religious"), ("test", "Test")]:
        adf = audio_df[audio_df["split"] == s]
        sns.kdeplot(adf["rms_db"], ax=axes[2], label=f"{lbl} (med={adf['rms_db'].median():.1f} dB)", color=PALETTE[s], linewidth=2.2)
    axes[2].set_title("So sánh âm lượng RMS (dBFS): Test vs Reliable vs Religious", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("RMS Loudness (dBFS)")
    axes[2].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_test_duration_and_acoustics.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 04: Speaker Analysis ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    spk_counts = [summary["splits"][s]["n_speakers"] for s in train_order]
    t_labels = [split_labels[s] for s in train_order]
    t_colors = [PALETTE[s] for s in train_order]
    bars = axes[0].barh(t_labels[::-1], spk_counts[::-1], color=t_colors[::-1], edgecolor="black")
    for b, v in zip(bars, spk_counts[::-1]):
        axes[0].text(v + 5, b.get_y() + b.get_height() / 2, f"{v}", va="center", fontweight="bold")
    axes[0].set_xlim(0, max(spk_counts) * 1.2)
    axes[0].set_title("Số lượng người nói (Speakers) mỗi tập", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Số speakers")

    # Cumulative hours per speaker (concentration curve)
    for s in ["reliable_train", "reliable_val", "uncertain_p1", "uncertain_p2", "uncertain_p3"]:
        sub_df = all_train[all_train["subsplit"] == s]
        spk_h = sub_df.groupby("speaker_id")["duration"].sum().sort_values(ascending=False) / 3600.0
        if len(spk_h) > 1:
            x = np.linspace(0, 100, len(spk_h))
            y = np.cumsum(spk_h.values) / spk_h.sum() * 100.0
            axes[1].plot(x, y, label=f"{split_labels[s]} (n={len(spk_h)})", color=PALETTE[s], linewidth=2.2)
    axes[1].plot([0, 100], [0, 100], "k--", alpha=0.4, label="Phân bố đều")
    axes[1].set_title("Đường cong tập trung thời lượng theo Speaker", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("% Speakers (xếp từ nhiều giờ nhất)")
    axes[1].set_ylabel("% Tổng thời lượng tích lũy")
    axes[1].legend(fontsize=8.5)

    # Speaker overlap heatmap
    mat = np.array([[overlap[s1][s2] for s2 in train_order] for s1 in train_order])
    sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", xticklabels=t_labels, yticklabels=t_labels, ax=axes[2], cbar=False)
    axes[2].set_title("Ma trận giao nhau Speaker giữa các tập", fontsize=12, fontweight="bold")
    axes[2].tick_params(axis="x", rotation=30, labelsize=8.5)
    axes[2].tick_params(axis="y", labelsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_speaker_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 05: Syllable Length & Speaking Rate ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for s in train_order:
        sub_df = all_train[all_train["subsplit"] == s]
        sns.kdeplot(sub_df["n_sylls"].clip(upper=80), ax=axes[0], label=f"{split_labels[s]} (med={sub_df['n_sylls'].median():.0f})", color=PALETTE[s], linewidth=2.0)
    axes[0].set_title("Phân phối số âm tiết / câu (sau syllabify, cắt tại 80)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Số âm tiết")
    axes[0].legend(fontsize=9)

    for s in train_order:
        sub_df = all_train[all_train["subsplit"] == s]
        sps = sub_df["syll_per_sec"].dropna()
        sns.kdeplot(sps[(sps >= 0) & (sps <= 12)], ax=axes[1], label=f"{split_labels[s]} (med={sps.median():.2f} syl/s)", color=PALETTE[s], linewidth=2.0)
    axes[1].set_title("Tốc độ nói (Âm tiết / giây) giữa các tập", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Âm tiết / giây")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_text_and_syllable_length.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 06: CRITICAL — Tone Distribution Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    tone_cols = [
        ("tone_pct_high", "Cao (1 - á)", "#e53e3e"),
        ("tone_pct_low", "Thấp (2 - à)", "#3182ce"),
        ("tone_pct_rising", "Lên (3 - ǎ)", "#38a169"),
        ("tone_pct_falling", "Xuống (4 - â)", "#d69e2e"),
        ("tone_pct_mid", "Ngang (5 - ā)", "#805ad5"),
        ("tone_pct_compound", "Thanh ghép", "#dd6b20"),
        ("tone_pct_unmarked", "Không dấu", "#cbd5e0"),
    ]
    bottom = np.zeros(len(train_order))
    x = np.arange(len(train_order))
    for key, lbl, col in tone_cols:
        vals = np.array([summary["splits"][s][key] for s in train_order])
        axes[0].bar(x, vals, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 5.0:
                axes[0].text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold",
                             color="white" if col not in ("#cbd5e0", "#d69e2e") else "black")
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(t_labels, rotation=22, ha="right")
    axes[0].set_ylabel("Tỷ lệ trên tổng số âm tiết (%)")
    axes[0].set_title("Tỷ lệ phân bố các thanh điệu theo từng tập dữ liệu", fontsize=12, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5, ncol=2)

    # Distribution of per-utterance tone_ratio across splits
    for s in train_order:
        tr = all_train[all_train["subsplit"] == s]["tone_ratio"].dropna()
        sns.kdeplot(tr, ax=axes[1], label=f"{split_labels[s]} (0-tone={summary['splits'][s]['zero_tone_utts_pct']:.1f}%)", color=PALETTE[s], linewidth=2.2)
    axes[1].set_title("Phân phối tỷ lệ âm tiết có dấu thanh trên mỗi câu", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Tỷ lệ âm tiết mang dấu thanh trong câu (0.0 -> 1.0)")
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_tone_distribution_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 07: Top Syllables & Zipf Coverage ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    top30 = all_toks.most_common(30)
    tok_names = [k for k, _ in top30][::-1]
    tok_vals = [v for _, v in top30][::-1]
    axes[0].barh(tok_names, tok_vals, color="#2b6cb0", alpha=0.88)
    axes[0].set_title("Top 30 âm tiết (kèm mã thanh điệu) phổ biến nhất", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Tần suất xuất hiện")
    axes[0].tick_params(axis="y", labelsize=9)

    # Cumulative coverage curve
    for name, counter, col in [
        ("Âm tiết gốc (không thanh)", all_base_toks, "#38a169"),
        ("Âm tiết có thanh (syllabify)", all_toks, "#2b6cb0"),
        ("Từ nguyên bản (raw words)", raw_words_all, "#e53e3e"),
    ]:
        counts = np.array(sorted(counter.values(), reverse=True), dtype=np.float64)
        cum = np.cumsum(counts) / counts.sum() * 100.0
        axes[1].plot(np.arange(1, len(cum) + 1), cum, label=f"{name} (V={len(counter):,})", color=col, linewidth=2.3)
    axes[1].set_xscale("log")
    axes[1].axhline(95, color="gray", linestyle="--", alpha=0.6)
    axes[1].axhline(99, color="gray", linestyle=":", alpha=0.6)
    axes[1].set_title("Độ phủ từ vựng tích lũy (Log scale) — Từ vs Âm tiết", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Số lượng token phổ biến nhất (log10)")
    axes[1].set_ylabel("Độ phủ toàn bộ corpus (%)")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_top_syllables_and_vocab.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 08: Religious Books Breakdown ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top_books = bib_books.head(20)
    axes[0].barh(top_books.index[::-1], top_books["hours"][::-1], color=PALETTE["religious"], alpha=0.88)
    axes[0].set_title(f"Top 20 sách Kinh Thánh trong Train_religious (tổng {len(bib_books)} sách)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Thời lượng (giờ)")

    axes[1].scatter(bib_books["hours"], bib_books["tone_pct"], s=bib_books["utterances"] / 5.0, color=PALETTE["religious"], alpha=0.7, edgecolor="black")
    for bk, row in bib_books.head(10).iterrows():
        axes[1].annotate(bk, (row["hours"], row["tone_pct"]), fontsize=8.5, xytext=(4, 2), textcoords="offset points")
    axes[1].set_title("Tỷ lệ đánh dấu thanh điệu theo từng sách Kinh Thánh", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Thời lượng sách (giờ)")
    axes[1].set_ylabel("Tỷ lệ âm tiết có dấu thanh (%)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_religious_books_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 09: Text Anomalies & Normalization Artifacts ---
    fig, ax = plt.subplots(figsize=(12, 5.2))
    artifact_cols = [
        ("has_punct", "Dấu câu (.,!?;:...)"),
        ("has_apostrophe", "Dấu lược âm (ɖ'é...)"),
        ("has_quote", "Dấu ngoặc kép (từ mượn)"),
        ("has_digit", "Chữ số (0-9)"),
        ("has_lookalike", "Ký tự gần giống (ε, đ...)"),
        ("has_newline", "Ký tự xuống dòng (\\n)"),
    ]
    mat_art = np.zeros((len(train_order), len(artifact_cols)))
    for i, s in enumerate(train_order):
        sub_df = all_train[all_train["subsplit"] == s]
        for j, (col, _) in enumerate(artifact_cols):
            mat_art[i, j] = 100.0 * sub_df[col].mean()
    sns.heatmap(
        mat_art,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=[lbl for _, lbl in artifact_cols],
        yticklabels=t_labels,
        ax=ax,
        cbar_kws={"label": "% số câu chứa đặc trưng"},
    )
    ax.set_title("Tỷ lệ câu chứa các ký tự đặc biệt trước khi chuẩn hóa qua syllabify.py (%)", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_text_anomalies_and_normalization.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 10: Duplicate / Repeated Transcriptions ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    dup_pcts = [summary["splits"][s]["dup_transcriptions_pct"] for s in train_order]
    bars = axes[0].barh(t_labels[::-1], dup_pcts[::-1], color=t_colors[::-1], edgecolor="black")
    for b, v in zip(bars, dup_pcts[::-1]):
        axes[0].text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold")
    axes[0].set_xlim(0, max(dup_pcts) * 1.2 + 5)
    axes[0].set_title("Tỷ lệ câu trùng lặp nội dung (sau syllabify) trong từng tập", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("% câu bị lặp lại")

    # Scatter of duration vs n_sylls (sampled) to show alignment / outlier structure
    samp = all_train.sample(min(15000, len(all_train)), random_state=42)
    for s in train_order:
        ss = samp[samp["subsplit"] == s]
        axes[1].scatter(ss["duration"].clip(upper=30), ss["n_sylls"].clip(upper=120), s=5, alpha=0.25, color=PALETTE[s], label=split_labels[s])
    axes[1].set_title("Tương quan Thời lượng vs Số âm tiết (phát hiện outliers)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Thời lượng (giây, cắt tại 30s)")
    axes[1].set_ylabel("Số âm tiết (cắt tại 120)")
    axes[1].legend(markerscale=3, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_duplicate_and_prompt_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 11: Audio Signal Quality Profiling ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    present_splits = [s for s in split_order if s in audio_df["split"].unique()]
    p_labels = [split_labels[s] for s in present_splits]
    p_colors = [PALETTE[s] for s in present_splits]

    sns.boxplot(data=audio_df, y="split", x="rms_db", order=present_splits, palette=PALETTE, ax=axes[0], showfliers=False)
    axes[0].set_yticklabels(p_labels)
    axes[0].set_title("Phân phối âm lượng RMS (dBFS)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("RMS (dBFS)")
    axes[0].set_ylabel("")

    sns.boxplot(data=audio_df, y="split", x="silence_ratio", order=present_splits, palette=PALETTE, ax=axes[1], showfliers=False)
    axes[1].set_yticklabels([])
    axes[1].set_title("Tỷ lệ khoảng lặng (< -40 dBFS)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Tỷ lệ im lặng (0 -> 1)")
    axes[1].set_ylabel("")

    sns.boxplot(data=audio_df, y="split", x="snr_proxy", order=present_splits, palette=PALETTE, ax=axes[2], showfliers=False)
    axes[2].set_yticklabels([])
    axes[2].set_title("Độ tương phản năng lượng (P90 - P10 dB, SNR proxy)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("dB (cao hơn = nền sạch hơn)")
    axes[2].set_ylabel("")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "11_audio_signal_quality.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Fig 12: Representative Waveforms & Spectrograms ---
    rep_items = [
        ("Reliable", rel_specs[0] if rel_specs else None),
        ("Uncertain", unc_specs[0] if unc_specs else None),
        ("Religious (Bible)", bib_specs[0] if bib_specs else None),
        ("Test", test_specs[0] if test_specs else None),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(15, 11))
    for row_idx, (title_prefix, item) in enumerate(rep_items):
        if item is None:
            continue
        apath, raw = item
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr = wf.getframerate()
            pcm = wf.readframes(wf.getnframes())
        y = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        t = np.arange(len(y)) / float(sr)

        axes[row_idx, 0].plot(t, y, linewidth=0.5, color="#2b6cb0")
        syll_txt = path_to_syll.get(apath, "(Test - no transcription)")
        if len(syll_txt) > 75:
            syll_txt = syll_txt[:72] + "..."
        axes[row_idx, 0].set_title(f"[{title_prefix}] {Path(apath).name} ({len(y)/sr:.2f}s) | {syll_txt}", fontsize=9.5, fontweight="bold")
        axes[row_idx, 0].set_ylabel("Amp")
        axes[row_idx, 0].set_ylim(-1.05, 1.05)

        f_hz, t_sec, Sxx = signal.spectrogram(y, fs=sr, nperseg=512, noverlap=384)
        Sxx_db = 10.0 * np.log10(Sxx + 1e-10)
        axes[row_idx, 1].pcolormesh(t_sec, f_hz / 1000.0, Sxx_db, shading="gouraud", cmap="magma", vmin=-90, vmax=-20)
        axes[row_idx, 1].set_title(f"[{title_prefix}] Spectrogram (0–8 kHz)", fontsize=9.5, fontweight="bold")
        axes[row_idx, 1].set_ylabel("Freq (kHz)")
        if row_idx == 3:
            axes[row_idx, 0].set_xlabel("Thời gian (giây)")
            axes[row_idx, 1].set_xlabel("Thời gian (giây)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "12_sample_spectrograms.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("All 12 figures generated successfully in docs/figures/!")


if __name__ == "__main__":
    main()
