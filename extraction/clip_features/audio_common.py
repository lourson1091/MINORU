"""Helpers of the ``audio_*`` clip-feature steps.

Every step writes WORK/clip_features/<group>.npz: ``names`` (column names of resources/clip_columns.txt), ``x`` (float32,
signals in the order of inputs.json). Columns of other steps are looked up by name in those files.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np

from shared.workdir import RESOURCES, Work

EARS = ("left", "right")


def model_columns(*prefixes: str) -> list[str]:
    """Columns the trained models expect whose name starts with one of ``prefixes``, in model order."""
    lines = (RESOURCES / "clip_columns.txt").read_text(encoding="utf-8").splitlines()
    return [name for name in lines if name.startswith(prefixes)]


def group_path(work: Work, group: str) -> Path:
    return work.dir("clip_features") / f"{group}.npz"


def csv_round_trip(value: float) -> float:
    """The value after the 12-digit CSV table it went through when the models were trained."""
    return float(f"{value:.12g}")


def save_group(work: Work, group: str, names: list[str], rows: list[dict], allow_missing: bool = False) -> None:
    """``rows``: one {column: value} per signal; None is stored as NaN. ``allow_missing``: absent keys are NaN too."""
    get = (lambda row, name: row.get(name)) if allow_missing else (lambda row, name: row[name])
    x = np.asarray([[np.nan if get(row, n) is None else get(row, n) for n in names] for row in rows],
                   dtype=np.float64).astype(np.float32)
    save_matrix(work, group, names, x)


def save_matrix(work: Work, group: str, names: list[str], x: np.ndarray) -> None:
    if np.isinf(x).any():
        raise ValueError(f"{group}: infinite feature value")
    path = group_path(work, group)
    temporary = path.with_name(f"tmp_{path.name}")
    np.savez(temporary, names=np.asarray(names), x=np.asarray(x, dtype=np.float32))
    temporary.replace(path)
    print(f"{group}: {x.shape[0]} signals, {x.shape[1]} columns", flush=True)


def load_columns(work: Work, names: list[str]) -> np.ndarray:
    """(signals, len(names)) float32, from whichever WORK/clip_features/*.npz holds each column."""
    where: dict[str, tuple[Path, int]] = {}
    for path in sorted(work.dir("clip_features").glob("*.npz")):
        with np.load(path) as data:
            for index, name in enumerate(data["names"].tolist()):
                where[name] = (path, index)
    missing = [n for n in names if n not in where]
    if missing:
        raise FileNotFoundError(f"{len(missing)} columns not yet in {work.root / 'clip_features'}, e.g. {missing[:3]}")
    out = np.empty((len(work.signals()), len(names)), dtype=np.float32)
    for path in {where[n][0] for n in names}:
        with np.load(path) as data:
            x = data["x"]
        targets = [i for i, n in enumerate(names) if where[n][0] == path]
        out[:, targets] = x[:, [where[names[i]][1] for i in targets]]
    return out


def transcripts(work: Work, model: str, source: str) -> dict:
    """{signal_id: {"ears": {"left": {...}, "right": {...}}}} written by the speech steps."""
    return json.loads((work.root / "speech" / "transcripts" / model / f"{source}.json").read_text(encoding="utf-8"))


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).casefold().replace("’", "'")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def edit_operations(reference: Iterable[str], hypothesis: Iterable[str]) -> dict[str, int]:
    """Unit-cost Levenshtein alignment; ties are broken on (distance, substitutions, deletions, insertions)."""
    ref, hyp = list(reference), list(hypothesis)
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, lhs in enumerate(ref, 1):
        current = [(i, 0, i, 0)]
        for j, rhs in enumerate(hyp, 1):
            if lhs == rhs:
                current.append(previous[j - 1])
                continue
            diagonal, deletion, insertion = previous[j - 1], previous[j], current[j - 1]
            current.append(min((diagonal[0] + 1, diagonal[1] + 1, diagonal[2], diagonal[3]),
                               (deletion[0] + 1, deletion[1], deletion[2] + 1, deletion[3]),
                               (insertion[0] + 1, insertion[1], insertion[2], insertion[3] + 1)))
        previous = current
    distance, substitution, deletion, insertion = previous[-1]
    return {"distance": distance, "substitution": substitution, "deletion": deletion, "insertion": insertion,
            "hits": len(ref) - substitution - deletion}


def text_agreement(reference: object, hypothesis: object) -> dict[str, float]:
    """Word / character error statistics of ``hypothesis`` against ``reference`` (both normalised here)."""
    lhs, rhs = normalize_text(reference), normalize_text(hypothesis)
    ref_words, hyp_words = lhs.split(), rhs.split()
    word = edit_operations(ref_words, hyp_words)
    char = edit_operations(lhs, rhs)
    union = set(ref_words) | set(hyp_words)
    return {
        "wer": float(word["distance"] / max(len(ref_words), 1)),
        "cer": float(char["distance"] / max(len(lhs), 1)),
        "word_accuracy": float(word["hits"] / max(len(ref_words), 1)),
        "ref_words": float(len(ref_words)),
        "ref_chars": float(len(lhs)),
        "hyp_words": float(len(hyp_words)),
        "hyp_chars": float(len(rhs)),
        "word_length_ratio": float(len(hyp_words) / max(len(ref_words), 1)),
        "char_length_ratio": float(len(rhs) / max(len(lhs), 1)),
        "substitution": float(word["substitution"]),
        "deletion": float(word["deletion"]),
        "insertion": float(word["insertion"]),
        "word_edit_distance": float(word["distance"]),
        "char_edit_distance": float(char["distance"]),
        "token_jaccard": float(len(set(ref_words) & set(hyp_words)) / len(union)) if union else 1.0,
        "exact": float(lhs == rhs),
    }


LENGTH_KEYS = ("ref_words", "ref_chars", "hyp_words", "hyp_chars", "word_length_ratio", "char_length_ratio")
