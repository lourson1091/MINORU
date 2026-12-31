"""Text normalisations, word / character alignment and summary statistics of the ASR features.

Three normalisations are in use and give different values, so each feature module states which one it needs.
"""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

CONTRACTIONS = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "ain't": "is not", "i'm": "i am", "you're": "you are",
    "we're": "we are", "they're": "they are", "it's": "it is", "that's": "that is", "there's": "there is",
    "i've": "i have", "you've": "you have", "we've": "we have", "they've": "they have", "i'll": "i will",
    "you'll": "you will", "we'll": "we will", "they'll": "they will",
}


def _alnum(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text))


def normalize(text: object, form: str = "NFKC") -> str:
    """Unicode normalisation, case folding, ASCII alphanumeric words."""
    return _alnum(unicodedata.normalize(form, str(text)).casefold().replace("’", "'"))


def normalize_expanded(text: object) -> str:
    """Like :func:`normalize` (lower case instead of case folding) with English contractions written out."""
    value = unicodedata.normalize("NFKC", str(text)).lower().replace("’", "'")
    for short, long in CONTRACTIONS.items():
        value = re.sub(rf"\b{re.escape(short)}\b", long, value)
    for suffix, word in (("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'m", " am")):
        value = re.sub(rf"{suffix}\b", word, value)
    return _alnum(value)


def edit_distance(left, right) -> int:
    """Unit-cost Levenshtein distance of two sequences."""
    left, right = list(left), list(right)
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def align_fewest_substitutions(reference: list, hypothesis: list) -> dict[str, int]:
    """Levenshtein alignment; among equally cheap paths the smallest (substitutions, deletions, insertions) wins."""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]          # (distance, sub, del, ins)
    for i, a in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, b in enumerate(hypothesis, 1):
            if a == b:
                current.append(previous[j - 1])
                continue
            d, x, y = previous[j - 1], previous[j], current[j - 1]
            current.append(min((d[0] + 1, d[1] + 1, d[2], d[3]),
                               (x[0] + 1, x[1], x[2] + 1, x[3]),
                               (y[0] + 1, y[1], y[2], y[3] + 1)))
        previous = current
    distance, sub, dele, ins = previous[-1]
    return {"distance": distance, "substitutions": sub, "deletions": dele, "insertions": ins,
            "hits": len(reference) - sub - dele}


def align_most_hits(reference: list, hypothesis: list) -> dict[str, int]:
    """Levenshtein alignment; among equally cheap paths the one with most hits wins."""
    previous = [(j, 0, 0, 0, j) for j in range(len(hypothesis) + 1)]       # (distance, -hits, sub, del, ins)
    for i, a in enumerate(reference, 1):
        current = [(i, 0, 0, i, 0)]
        for j, b in enumerate(hypothesis, 1):
            if a == b:
                cost, hits, sub, dele, ins = previous[j - 1]
                current.append((cost, hits - 1, sub, dele, ins))
                continue
            d, x, y = previous[j - 1], previous[j], current[j - 1]
            current.append(min((d[0] + 1, d[1], d[2] + 1, d[3], d[4]),
                               (x[0] + 1, x[1], x[2], x[3] + 1, x[4]),
                               (y[0] + 1, y[1], y[2], y[3], y[4] + 1)))
        previous = current
    distance, hits, sub, dele, ins = previous[-1]
    return {"distance": distance, "substitutions": sub, "deletions": dele, "insertions": ins, "hits": -hits}


def jaccard(left: list[str], right: list[str]) -> float:
    union = set(left) | set(right)
    return len(set(left) & set(right)) / len(union) if union else 1.0


def stats(values: list[float] | None, quantiles=(("p10", 0.10), ("p25", 0.25))) -> dict[str, float]:
    """mean / variance / minimum / quantiles / median / maximum of a token series; NaN if it is empty."""
    names = ["mean", "variance", "minimum", *[n for n, _ in quantiles], "median", "maximum"]
    if not values:
        return {n: math.nan for n in names}
    a = np.asarray(values, dtype=float)
    out = {"mean": float(a.mean()), "variance": float(a.var()), "minimum": float(a.min())}
    out.update({n: float(np.quantile(a, q)) for n, q in quantiles})
    out.update({"median": float(np.median(a)), "maximum": float(a.max())})
    return out
