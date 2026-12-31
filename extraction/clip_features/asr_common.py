"""Input and output shared by the clip-level ASR, encoder, distance and HeartTranscriptor features.

Reads   WORK/speech/transcripts/<model>/<source>.json
Writes  WORK/clip_features/<group>.npz   names (str), x float32 (signals in inputs.json order, columns)

The feature models were trained on values that had passed through a CSV file before the cast to float32, so
:func:`table` sends every table through the same text round trip.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.workdir import Work

EARS = ("left", "right")


def transcripts(work: Work, model: str, source: str) -> dict:
    """{signal_id: record} of one speech model on one source."""
    return json.loads((work.root / "speech" / "transcripts" / model / f"{source}.json").read_text(encoding="utf-8"))


def table(rows: list[dict]) -> pd.DataFrame:
    """Rows (dicts with the same keys) written as CSV text and read back."""
    buffer = io.StringIO()
    pd.DataFrame(rows).to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer)


def group_path(work: Work, group: str) -> Path:
    return work.root / "clip_features" / f"{group}.npz"


def save_group(work: Work, group: str, names: list[str], x: np.ndarray) -> None:
    path = work.dir("clip_features") / f"{group}.npz"
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (len(work.signals()), len(names)) or len(set(names)) != len(names):
        raise ValueError(f"{group}: {x.shape} does not match {len(names)} unique names")
    temporary = path.with_name(f"{group}.tmp.npz")
    np.savez(temporary, names=np.array(names), x=x)
    temporary.replace(path)
    print(f"{group}: {x.shape[0]} signals x {x.shape[1]} features -> {path}", flush=True)


def save_rows(work: Work, group: str, rows: list[dict]) -> None:
    """CSV round trip of per-signal rows, then float64 -> float32."""
    frame = table(rows)
    save_group(work, group, list(frame.columns), frame.to_numpy(np.float64))
