"""Inputs shared by the word-feature modules: JSON outputs of the speech steps, CSV rounding, the code of the
CLIP1 system Stereo Chorus of Whispers.

Reads WORK/speech/ (see the speech modules for the formats) and the third-party repository of that system.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd

from shared.workdir import Work

EARS = ("left", "right")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def transcripts(work: Work, model: str, source: str) -> dict:
    return read_json(work.root / "speech" / "transcripts" / model / f"{source}.json")


def csv_round_trip(frame: pd.DataFrame, float_format: str | None = None) -> pd.DataFrame:
    """Write as CSV and read back. The trained features went through CSV files, which rounds some floats."""
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, float_format=float_format)
    buffer.seek(0)
    return pd.read_csv(buffer, dtype={"signal_id": str})


def use_clip1_code(work: Work) -> Path:
    """Make the CLIP1 system Stereo Chorus of Whispers and its extra packages importable; returns the repo."""
    repo = work.third_party("dnsmos_onnx").parent
    for path in (str(repo), str(work.third_party("clip1_deps"))):
        if path not in sys.path:
            sys.path.insert(0, path)
    return repo
