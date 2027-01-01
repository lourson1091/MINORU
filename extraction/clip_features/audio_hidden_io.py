"""Batching and storage shared by audio_hidden_qwen and audio_hidden_parakeet."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from shared.workdir import Work
from speech.common import load_ears, units


def hidden_path(work: Work, model: str) -> Path:
    return work.dir("clip_features", "hidden") / f"{model}.npz"


def pool_stems(work: Work, source: str, encode: Callable[[list[np.ndarray]], list[np.ndarray]], batch: int) -> np.ndarray:
    """(signals, 2, dim) float16. ``encode``: waveforms [signal 1 left, signal 1 right, ...] -> float16 (frames, dim).
    Identical Audio2 vocals are encoded once (first occurrence), which also decides who shares a batch."""
    index = {s.signal_id: row for row, s in enumerate(work.signals())}
    jobs = units(work, f"{source}_vocals", dedup=source == "audio2")
    out: list = [None] * len(index)
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        states = encode([ear for path, _ in chunk for ear in load_ears(path)[0]])
        for i, (_, signal_ids) in enumerate(chunk):
            pooled = np.stack([x.astype(np.float32).mean(axis=0) for x in states[2 * i:2 * i + 2]]).astype(np.float16)
            for signal_id in signal_ids:
                out[index[signal_id]] = pooled
    return np.stack(out)


def save_hidden(work: Work, model: str, vocal1: np.ndarray, vocal2: np.ndarray) -> None:
    path = hidden_path(work, model)
    temporary = path.with_name(f"tmp_{path.name}")
    np.savez(temporary, vocal1=vocal1, vocal2=vocal2)
    temporary.replace(path)
    print(f"{model}: {len(vocal1)} signals", flush=True)
