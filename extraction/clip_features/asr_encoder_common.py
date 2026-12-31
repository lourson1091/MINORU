"""Whole-clip encoder means: which recordings are encoded, in which batches, and where they are stored.

Sources: audio1 (one item per signal), audio2_vocals and audio2 (identical files are encoded once, in order of first
appearance, which also decides who shares a batch). Each ear is encoded on its own, averaged over the valid frames,
and the two ear vectors are averaged.

Writes  WORK/clip_features/encoder_means/<model>.npz
        audio1, audio2_vocals, audio2: float32 (signals in inputs.json order, D)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np

from shared.workdir import Signal, Work
from word_embeddings.word_pooling import load_ears

SOURCES = ("audio1", "audio2_vocals", "audio2")

Encode = Callable[[list[np.ndarray]], np.ndarray]           # [L0, R0, L1, R1, ...] -> float32 (waveforms, D)


def means_path(work: Work, model: str) -> Path:
    return work.root / "clip_features" / "encoder_means" / f"{model}.npz"


def items(work: Work, signals: list[Signal], source: str) -> list[tuple[Path, list[int]]]:
    """(file, rows that use it)."""
    if source == "audio1":
        return [(s.audio1, [row]) for row, s in enumerate(signals)]
    found: dict[str, tuple[Path, list[int]]] = {}
    for row, s in enumerate(signals):
        path = s.audio2 if source == "audio2" else work.stem("audio2", s.signal_id)
        found.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), (path, []))[1].append(row)
    return list(found.values())


def encode_sources(work: Work, model: str, encode: Encode, batch_size: int, rate: int = 16_000) -> None:
    """Encode all three sources and write the file of one model. ``batch_size`` counts stereo recordings."""
    signals = work.signals()
    out = {}
    for source in SOURCES:
        todo = items(work, signals, source)
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            ears = encode([wave for path, _ in batch for wave in load_ears(path, rate)])
            matrix = out.setdefault(source, np.empty((len(signals), ears.shape[1]), dtype=np.float32))
            for i, (_, rows) in enumerate(batch):
                matrix[rows] = ears[2 * i:2 * i + 2].astype(np.float32).mean(axis=0)
            print(f"{model} {source}: {min(start + batch_size, len(todo))}/{len(todo)}", flush=True)
    path = means_path(work, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{model}.tmp.npz")
    np.savez(temporary, **out)
    temporary.replace(path)
