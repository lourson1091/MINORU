"""Word-timing features from the two alignments of the lyrics (on the vocal stem of audio1 and of audio2).

Reads WORK/speech/alignment/{audio1_vocals,audio2_vocals}.json. The audio1 alignment defines the word intervals of the
acoustic and masking features; the audio2 one is compared with it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from shared.workdir import Signal, Work
from word_features.sources import csv_round_trip, read_json


def _table(records: dict, signals: list[Signal]) -> pd.DataFrame:
    return pd.DataFrame([{
        "start": word["start_time"], "end": word["end_time"], "duration": word["duration_seconds"],
        "confidence": word["alignment_confidence"], "status": word["alignment_status"],
        "flags": "|".join(word.get("failure_reasons", []))}
        for signal in signals for word in records[signal.signal_id]["words"]])


def alignment_table(work: Work, signals: list[Signal]) -> pd.DataFrame:
    """One row per word, in signal and word order."""
    root = work.root / "speech" / "alignment"
    first = csv_round_trip(_table(read_json(root / "audio1_vocals.json"), signals))
    second = csv_round_trip(_table(read_json(root / "audio2_vocals.json"), signals), "%.10g")
    out = pd.DataFrame({
        "align_start_time": first["start"], "align_end_time": first["end"], "align_duration": first["duration"],
        "align_alignment_confidence": first["confidence"]})
    for name, status in (("ok", "ok"), ("low_confidence", "low_confidence"), ("failed", "failed")):
        out[f"alignment_is_{name}"] = (first["status"] == status).astype(float)
    out["alignment_has_quality_flag"] = first["flags"].fillna("").ne("").astype(float)
    for name in ("start", "end", "duration", "confidence"):
        out[f"vocal2_align_{name}"] = second[name]
    for name, status in (("ok", "ok"), ("low", "low_confidence"), ("failed", "failed")):
        out[f"vocal2_align_is_{name}"] = (second["status"] == status).astype(float)
    inter = np.maximum(0.0, np.minimum(second["end"], first["end"]) - np.maximum(second["start"], first["start"]))
    union = np.maximum(second["end"], first["end"]) - np.minimum(second["start"], first["start"])
    out["vocal_align_diff_dstart_ms"] = (second["start"] - first["start"]) * 1000
    out["vocal_align_diff_dend_ms"] = (second["end"] - first["end"]) * 1000
    out["vocal_align_diff_iou"] = np.where(union > 0, inter / union, 0.0)
    return out
