"""Signal statistics of the separated stems (read later by the clip-level separation-quality features)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

EPSILON = 1e-12


def _spectral(channel: np.ndarray, rate: int) -> dict[str, float]:
    frame = 2048
    hop = 1024
    if len(channel) < frame:
        channel = np.pad(channel, (0, frame - len(channel)))
    count = 1 + (len(channel) - frame) // hop
    indices = np.arange(frame)[None, :] + hop * np.arange(count)[:, None]
    values = channel[indices] * np.hanning(frame)[None, :]
    power = np.abs(np.fft.rfft(values, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(frame, 1.0 / rate)
    total = np.maximum(power.sum(axis=1), EPSILON)
    centroid = (power * frequencies[None, :]).sum(axis=1) / total
    bandwidth = np.sqrt(
        (power * (frequencies[None, :] - centroid[:, None]) ** 2).sum(axis=1) / total
    )
    geometric = np.exp(np.mean(np.log(power + EPSILON), axis=1))
    flatness = geometric / np.maximum(power.mean(axis=1), EPSILON)
    cumulative = np.cumsum(power, axis=1)
    rolloff_index = np.argmax(cumulative >= 0.85 * total[:, None], axis=1)
    rolloff = frequencies[rolloff_index]
    result: dict[str, float] = {}
    for name, data in (
        ("centroid_hz", centroid), ("bandwidth_hz", bandwidth),
        ("flatness", flatness), ("rolloff85_hz", rolloff),
    ):
        result[f"spectral_{name}_mean"] = float(np.mean(data))
        result[f"spectral_{name}_std"] = float(np.std(data))
    for name, low, high in (
        ("0_500", 0.0, 500.0), ("500_2000", 500.0, 2000.0),
        ("2000_4000", 2000.0, 4000.0), ("4000_nyquist", 4000.0, rate / 2 + 1.0),
    ):
        mask = (frequencies >= low) & (frequencies < high)
        result[f"band_ratio_{name}"] = float(np.mean(power[:, mask].sum(axis=1) / total))
    return result


def audio_metrics(audio: np.ndarray, rate: int) -> dict[str, Any]:
    if audio.ndim != 2:
        raise ValueError("Audio metrics require [samples, channels]")
    finite = np.isfinite(audio)
    values: dict[str, Any] = {
        "sample_rate": int(rate),
        "samples": int(audio.shape[0]),
        "channels": int(audio.shape[1]),
        "duration_seconds": float(audio.shape[0] / rate),
        "nan_count": int(np.isnan(audio).sum()),
        "inf_count": int(np.isinf(audio).sum()),
        "finite": bool(finite.all()),
    }
    for index, ear in enumerate(("left", "right")[: audio.shape[1]]):
        channel = audio[:, index].astype(np.float64)
        rms = math.sqrt(float(np.mean(channel**2)))
        values[ear] = {
            "peak_amplitude": float(np.max(np.abs(channel))),
            "rms": rms,
            "rms_dbfs": float(20.0 * math.log10(max(rms, EPSILON))),
            "silence_ratio_abs_le_1e-4": float(np.mean(np.abs(channel) <= 1e-4)),
            "clipping_ratio_abs_ge_1": float(np.mean(np.abs(channel) >= 1.0)),
            **_spectral(channel, rate),
        }
    mono = audio.mean(axis=1, dtype=np.float64)
    values["aggregate"] = {
        "peak_amplitude": float(np.max(np.abs(audio))),
        "rms": math.sqrt(float(np.mean(audio.astype(np.float64) ** 2))),
        "silence_ratio_abs_le_1e-4": float(np.mean(np.abs(audio) <= 1e-4)),
        "clipping_ratio_abs_ge_1": float(np.mean(np.abs(audio) >= 1.0)),
        **_spectral(mono, rate),
    }
    return values


def separation_quality(mixture: np.ndarray, vocals: np.ndarray, residual: np.ndarray, rate: int) -> dict[str, Any]:
    length = min(len(mixture), len(vocals), len(residual))
    if length < 1:
        raise ValueError("Empty separator output")
    mix, voc, res = mixture[:length], vocals[:length], residual[:length]
    reconstruction = voc + res - mix
    mix_rms = math.sqrt(float(np.mean(mix.astype(np.float64) ** 2)))
    voc_rms = math.sqrt(float(np.mean(voc.astype(np.float64) ** 2)))
    res_rms = math.sqrt(float(np.mean(res.astype(np.float64) ** 2)))
    output = {
        "mixture": audio_metrics(mix, rate),
        "vocals": audio_metrics(voc, rate),
        "residual": audio_metrics(res, rate),
        "relations": {
            "vocals_to_mixture_rms_ratio": float(voc_rms / max(mix_rms, EPSILON)),
            "vocals_to_mixture_rms_db": float(20.0 * math.log10(max(voc_rms, EPSILON) / max(mix_rms, EPSILON))),
            "residual_to_mixture_energy_ratio": float((res_rms**2) / max(mix_rms**2, EPSILON)),
            "residual_to_mixture_rms_db": float(20.0 * math.log10(max(res_rms, EPSILON) / max(mix_rms, EPSILON))),
            "reconstruction_rmse": math.sqrt(float(np.mean(reconstruction.astype(np.float64) ** 2))),
            "length_samples_compared": int(length),
            "duration_delta_vocals_minus_input_seconds": float((len(vocals) - len(mixture)) / rate),
        },
        "interpretation": "Energy ratios are separator-output proxies, not ground-truth SNR or separation accuracy.",
    }
    return output
