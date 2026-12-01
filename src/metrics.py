"""Validation metrics.

- syllable_wer: corpus (micro) syllable error rate = total edits / total reference syllables.
- leaderboard_score: the OFFICIAL Zindi metric (organizers' data/score.py, 2026-11-24 revision):
  per-utterance syllable WER_i = E_i / n_i, aggregated as sum(sqrt(n_i) * WER_i) / sum(sqrt(n_i)).
  Utterances with an empty reference are skipped.
"""
from rapidfuzz.distance import Levenshtein
from data.syllabify import syllabify
from data.score import measure


def score_pairs(pairs):
    errors, nref = 0, 0
    for ref, hyp in pairs:
        r, h = syllabify(ref).split(), syllabify(hyp).split()
        errors += Levenshtein.distance(r, h)
        nref += len(r)
    diagnostics = measure(pairs)
    return {"syllable_wer": errors / max(1, nref), "leaderboard_score": diagnostics["score"],
            "errors": errors, "reference_syllables": nref, "utterances": len(pairs),
            "conditional_ter": diagnostics["TER_conditional"],
            "segmental_ser": diagnostics["segmental_SER_without_tones"],
            "official_tser": diagnostics["TSER"]}


def tone_confusion(pairs):
    """Aggregate tone confusion over syllables whose letters match in the segmental alignment
    (same alignment as the official conditional TER). Keys 'ref->hyp' with tone digits ('' = unmarked)."""
    import collections
    from data.score import _base_tone, _equal_pairs, tokens
    counts = collections.Counter()
    for ref, hyp in pairs:
        r, h = [_base_tone(t) for t in tokens(ref)], [_base_tone(t) for t in tokens(hyp)]
        for i, j in _equal_pairs([b for b, _ in r], [b for b, _ in h]):
            counts[(r[i][1] or "0", h[j][1] or "0")] += 1
    labels = sorted({k for pair in counts for k in pair})
    return {"labels": labels, "matrix": [[counts[(a, b)] for b in labels] for a in labels]}


def per_group_scores(rows, pairs, key):
    """Official score per group (e.g. speaker_id); aggregate numbers only."""
    import collections
    groups = collections.defaultdict(list)
    for row, pair in zip(rows, pairs):
        groups[row.get(key) or "unknown"].append(pair)
    out = []
    for name, items in sorted(groups.items()):
        s = score_pairs(items)
        out.append({key: name, "utterances": len(items), "leaderboard_score": s["leaderboard_score"],
                    "syllable_wer": s["syllable_wer"], "conditional_ter": s["conditional_ter"]})
    return out
