from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def read_stereo(path: Path, expected_rate: int | None = None) -> tuple[np.ndarray, int]:
    """(samples, 2) float32 and the sample rate."""
    audio, rate = sf.read(path, always_2d=True, dtype="float32")
    if audio.shape[1] != 2:
        raise ValueError(f"expected stereo audio: {path}: {audio.shape}")
    if expected_rate is not None and rate != expected_rate:
        raise ValueError(f"expected {expected_rate} Hz: {path}: {rate}")
    if not np.isfinite(audio).all():
        raise ValueError(f"NaN / Inf in audio: {path}")
    return audio, int(rate)
