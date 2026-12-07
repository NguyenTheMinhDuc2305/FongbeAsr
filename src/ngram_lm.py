"""Zero-dependency Frugal Syllable N-gram LM (Stupid Backoff / Kneser-Ney) + CTC Prefix Beam Search N-best Rescoring.

Designed for Fongbe ASR where the entire syllabified vocabulary is only ~3,755 tonal syllables (val OOV = 0.031%).
Runs 100% offline with stdlib + numpy/torch only (no C++ kenlm/pyctcdecode build issues during Frugal audit).
"""
import argparse
import collections
import gzip
import json
import math
from pathlib import Path
from data.syllabify import syllabify
from src.common import read_csv


class SyllableNGramLM:
    """Compact 4-gram/5-gram Stupid-Backoff language model over syllabified Fongbe text."""

    def __init__(self, order=5, alpha=0.4, counts=None, totals=None, vocab_size=0):
        self.order = int(order)
        self.alpha = float(alpha)
        self.log_alpha = math.log(self.alpha)
        # counts[n] maps tuple(context_str_ids) -> {next_token: count} or flat key -> log_prob
        self.log_probs = counts or {}  # dict[str, float]: "s1 s2 ... sk" -> log P(sk | s1..sk-1)
        self.vocab_size = int(vocab_size)
        self.unk_logp = -math.log(max(self.vocab_size, 1000) * 10.0)

    @classmethod
    def train(cls, texts, order=5, min_count=2, alpha=0.4):
        ngram_counts = [collections.Counter() for _ in range(order + 1)]
        context_totals = [collections.Counter() for _ in range(order + 1)]
        vocab = set()
        for raw in texts:
            syls = syllabify(raw).split()
            if not syls:
                continue
            vocab.update(syls)
            seq = ["<s>"] + syls + ["</s>"]
            for n in range(1, order + 1):
                for i in range(len(seq) - n + 1):
                    ng = tuple(seq[i:i + n])
                    ngram_counts[n][ng] += 1
                    context_totals[n][ng[:-1]] += 1
        log_probs = {}
        total_unigrams = sum(ngram_counts[1].values()) + len(vocab)
        for ng, cnt in ngram_counts[1].items():
            log_probs[ng[0]] = round(math.log((cnt + 1.0) / total_unigrams), 5)
        for n in range(2, order + 1):
            for ng, cnt in ngram_counts[n].items():
                if cnt < min_count:
                    continue
                denom = context_totals[n][ng[:-1]]
                log_probs[" ".join(ng)] = round(math.log(cnt / denom), 5)
        return cls(order=order, alpha=alpha, counts=log_probs, vocab_size=len(vocab))

    def score_syllables(self, syls):
        if not syls:
            return self.unk_logp
        seq = ["<s>"] + list(syls) + ["</s>"]
        total = 0.0
        lp = self.log_probs
        order = self.order
        log_alpha = self.log_alpha
        for i in range(1, len(seq)):
            start = max(0, i - order + 1)
            found = None
            backoff = 0.0
            for s in range(start, i + 1):
                key = " ".join(seq[s:i + 1]) if s < i else seq[i]
                val = lp.get(key)
                if val is not None:
                    found = backoff + val
                    break
                backoff += log_alpha
            total += found if found is not None else (backoff + self.unk_logp)
        return total

    def score_text(self, text):
        return self.score_syllables(syllabify(text).split())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"order": self.order, "alpha": self.alpha, "vocab_size": self.vocab_size, "log_probs": self.log_probs}
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        return path

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(order=payload["order"], alpha=payload["alpha"],
                   counts=payload["log_probs"], vocab_size=payload["vocab_size"])


def _logsumexp2(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return (a + math.log1p(math.exp(b - a))) if a >= b else (b + math.log1p(math.exp(a - b)))


def ctc_prefix_beam_search(log_probs, tokenizer, beam_width=20, top_k_tokens=6, blank_skip_prob=0.995):
    """Fast CTC prefix beam search returning [(plain_text, ctc_log_prob), ...] sorted descending.

    log_probs: 2D numpy/torch array [T, V] in log-probability space.
    """
    import numpy as np
    lp = log_probs.detach().cpu().numpy() if hasattr(log_probs, "detach") else np.asarray(log_probs)
    blank = tokenizer.blank_id
    T, V = lp.shape
    blank_skip_logp = math.log(blank_skip_prob)
    # beam: dict[tuple[int, ...], tuple[float, float]] -> (p_blank, p_non_blank)
    beam = {(): (0.0, -math.inf)}
    for t in range(T):
        row = lp[t]
        b_lp = float(row[blank])
        if b_lp >= blank_skip_logp:
            # Frame is overwhelmingly blank: skip non-blank expansions for huge speedup
            next_beam = {}
            for prefix, (pb, pnb) in beam.items():
                next_beam[prefix] = (_logsumexp2(pb + b_lp, pnb + b_lp), -math.inf)
            beam = next_beam
            continue
        # Only consider top_k_tokens non-blank symbols per frame
        top_idx = np.argpartition(row, -top_k_tokens)[-top_k_tokens:]
        next_beam = {}
        for prefix, (pb, pnb) in beam.items():
            p_tot = _logsumexp2(pb, pnb)
            # Blank transition
            cur_pb, cur_pnb = next_beam.get(prefix, (-math.inf, -math.inf))
            next_beam[prefix] = (_logsumexp2(cur_pb, p_tot + b_lp), cur_pnb)
            last = prefix[-1] if prefix else None
            for idx in top_idx:
                c = int(idx)
                if c == blank:
                    continue
                c_lp = float(row[c])
                if c == last:
                    # Repeat same token without blank -> stays on same prefix
                    cur_pb, cur_pnb = next_beam.get(prefix, (-math.inf, -math.inf))
                    next_beam[prefix] = (cur_pb, _logsumexp2(cur_pnb, pnb + c_lp))
                    # Repeat same token after blank -> extends prefix
                    npref = prefix + (c,)
                    npb, npnb = next_beam.get(npref, (-math.inf, -math.inf))
                    next_beam[npref] = (npb, _logsumexp2(npnb, pb + c_lp))
                else:
                    npref = prefix + (c,)
                    npb, npnb = next_beam.get(npref, (-math.inf, -math.inf))
                    next_beam[npref] = (npb, _logsumexp2(npnb, p_tot + c_lp))
        # Prune to beam_width
        scored = sorted(next_beam.items(), key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]), reverse=True)[:beam_width]
        beam = dict(scored)
    hyps = []
    for prefix, (pb, pnb) in beam.items():
        hyps.append((tokenizer.decode(prefix, ctc=False), _logsumexp2(pb, pnb)))
    hyps.sort(key=lambda x: x[1], reverse=True)
    return hyps


def rescore_with_lm(hyps, lm, lm_weight=0.35, syl_bonus=0.2):
    """Pick best hypothesis from N-best list using Syllable N-gram LM."""
    best_text, best_score = "", -math.inf
    for text, am_score in hyps:
        syls = syllabify(text).split()
        lm_score = lm.score_syllables(syls)
        total = am_score + lm_weight * lm_score + syl_bonus * len(syls)
        if total > best_score:
            best_score = total
            best_text = text
    return best_text


def main():
    p = argparse.ArgumentParser(description="Train a compact Frugal Syllable N-gram LM on clean training text")
    p.add_argument("--train-csv", default="data/splits/all_labels_valspk_jdg_v1/train.csv")
    p.add_argument("--sources", nargs="+", default=["reliable", "religious"])
    p.add_argument("--order", type=int, default=5)
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--output", default="outputs/lm/fongbe_syl_5gram.json.gz")
    a = p.parse_args()
    rows = read_csv(a.train_csv)
    texts = [r["transcription"] for r in rows if r.get("source") in set(a.sources)]
    lm = SyllableNGramLM.train(texts, order=a.order, min_count=a.min_count)
    out = lm.save(a.output)
    print(f"Trained {a.order}-gram syllable LM on {len(texts)} clean utterances "
          f"(vocab={lm.vocab_size}, entries={len(lm.log_probs)}) -> {out} ({out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
