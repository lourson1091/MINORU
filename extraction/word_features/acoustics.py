"""Level and spectral statistics of each word interval in audio1, audio2 and their vocal stems, per ear.

Reads the recordings and WORK/stems/. Intervals come from the audio1 alignment. ``pad0`` in the column names means
that no context is added around the word. vocal1 / vocal2 are the vocal stems of audio1 / audio2.
"""
from __future__ import annotations

import math

import numpy as np
import soundfile as sf

from shared.workdir import Signal, Work

METRICS = ("rms", "log_energy_db", "spectral_centroid_hz", "spectral_flatness", "spectral_rolloff85_hz",
           "spectral_flux", "voiced_ratio_proxy", "silence_ratio", "vad_fraction")
DELTAS = (("audio2", "audio1"), ("vocal1", "audio1"), ("vocal2", "audio2"), ("vocal2", "vocal1"))
EPS = 1e-12


def _channel(signal: np.ndarray, rate: int) -> dict[str, float]:
    signal = np.asarray(signal, dtype=np.float64)
    size = min(1024, max(64, 2 ** int(np.floor(np.log2(max(signal.size, 64))))))
    hop = max(size // 4, 1)
    padded = np.pad(signal, (0, size - signal.size)) if signal.size < size else signal
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop][:1 + max(0, (padded.size - size) // hop)]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(size)[None, :], axis=1)) + EPS
    power = spectrum * spectrum
    freq = np.fft.rfftfreq(size, 1.0 / rate)
    total = power.sum(axis=1) + EPS
    centroid = np.sum(power * freq[None, :], axis=1) / total
    rolloff = freq[np.argmax(np.cumsum(power, axis=1) / total[:, None] >= 0.85, axis=1)]
    flatness = np.exp(np.mean(np.log(spectrum), axis=1)) / np.mean(spectrum, axis=1)
    normalized = spectrum / (np.linalg.norm(spectrum, axis=1, keepdims=True) + EPS)
    flux = np.sqrt(np.sum(np.diff(normalized, axis=0) ** 2, axis=1)) if len(normalized) > 1 else np.zeros(1)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + EPS)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    peak_db = 20.0 * np.log10(max(float(np.max(frame_rms)), EPS))
    frame_db = 20.0 * np.log10(frame_rms + EPS)
    active = (frame_db >= max(-55.0, peak_db - 35.0)).astype(float)
    voiced = ((zcr < 0.20) & (active > 0.5)).astype(float)
    return {
        "rms": float(np.sqrt(np.mean(signal * signal))),
        "log_energy_db": float(10.0 * np.log10(np.mean(signal * signal) + EPS)),
        "spectral_centroid_hz": float(np.mean(centroid)),
        "spectral_flatness": float(np.mean(flatness)),
        "spectral_rolloff85_hz": float(np.mean(rolloff)),
        "spectral_flux": float(np.mean(flux)),
        "voiced_ratio_proxy": float(np.mean(voiced)),
        "silence_ratio": float(np.mean(frame_db < -55.0)),
        "vad_fraction": float(np.mean(active)),
    }


def _segment(audio: np.ndarray, rate: int, start: float, end: float) -> dict[str, float]:
    left = max(0, min(len(audio), int(math.floor(start * rate))))
    right = max(left, min(len(audio), int(math.ceil(end * rate))))
    out = {"available": float(right > left), "observed_seconds": float((right - left) / rate)}
    if right <= left:
        out["better_ear_is_right"] = math.nan
        out.update({f"{m}_{kind}": math.nan for m in METRICS for kind in ("left", "right", "mean", "better")})
        return out
    channels = [_channel(audio[left:right, ear], rate) for ear in range(2)]
    better = int(np.argmax([channels[0]["rms"], channels[1]["rms"]]))
    out["better_ear_is_right"] = float(better == 1)
    for metric in METRICS:
        values = [channels[0][metric], channels[1][metric]]
        out.update({f"{metric}_left": values[0], f"{metric}_right": values[1],
                    f"{metric}_mean": float(np.nanmean(values)), f"{metric}_better": values[better]})
    return out


def acoustic_rows(work: Work, signal: Signal, aligned: list[dict]) -> list[dict]:
    """One dict per word of the audio1 alignment (``aligned``)."""
    paths = {"audio1": signal.audio1, "audio2": signal.audio2,
             "vocal1": work.stem("audio1", signal.signal_id), "vocal2": work.stem("audio2", signal.signal_id)}
    loaded = {}
    for source, path in paths.items():
        audio, rate = sf.read(path, always_2d=True, dtype="float32")
        if audio.shape[1] != 2 or not np.isfinite(audio).all():
            raise ValueError(f"expected finite stereo audio: {path}")
        loaded[source] = (audio, int(rate))
    rows = []
    for word in aligned:
        values = {source: _segment(audio, rate, float(word["start_time"]), float(word["end_time"]))
                  for source, (audio, rate) in loaded.items()}
        row = {f"{source}_pad0_{key}": value for source, stats in values.items() for key, value in stats.items()}
        for left, right in DELTAS:
            for key in values[left]:
                if key != "available":
                    row[f"delta_{left}_minus_{right}_pad0_{key}"] = values[left][key] - values[right][key]
        rows.append(row)
    return rows
