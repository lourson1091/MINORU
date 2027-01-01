"""How much the accompaniment masks the vocals during each word (from the separated stems).

Reads WORK/stems/{audio1,audio2}/<signal>/{vocals,instrumental}, the Audio1 word alignment and the teacher-forced
Whisper entropies. In column names a1 / a2 are the stems of Audio1 / Audio2; both use the Audio1 word intervals.
Words with a failed alignment (or no audio) get zeros and are flagged by the validity columns.
"""
from __future__ import annotations

import math

import numpy as np
import soundfile as sf

from shared.workdir import Signal, Work
from word_features.sources import EARS

EPSILON = 1e-12
N_FFT = 1024
HOP = 256
BANDS_HZ = ((80, 500), (500, 2000), (2000, 8000))
MAIN_BAND_FRACTION = 0.8


def _frames(values: np.ndarray) -> np.ndarray:
    if len(values) < N_FFT:
        values = np.pad(values, (0, N_FFT - len(values)))
    count = 1 + max(0, (len(values) - N_FFT) // HOP)
    return values[np.arange(N_FFT)[None, :] + HOP * np.arange(count)[:, None]]


def _db(numerator: float, denominator: float) -> float:
    return float(10.0 * math.log10((numerator + EPSILON) / (denominator + EPSILON)))


def _ear(vocal: np.ndarray, instrumental: np.ndarray, rate: int) -> dict[str, float]:
    vocal = np.asarray(vocal, dtype=np.float64)
    instrumental = np.asarray(instrumental, dtype=np.float64)
    ev, ei = float(np.mean(vocal**2)), float(np.mean(instrumental**2))
    pv = np.abs(np.fft.rfft(_frames(vocal) * np.hanning(N_FFT)[None, :], axis=1)) ** 2
    pi = np.abs(np.fft.rfft(_frames(instrumental) * np.hanning(N_FFT)[None, :], axis=1)) ** 2
    frequencies = np.fft.rfftfreq(N_FFT, 1.0 / rate)
    ratio = 10.0 * np.log10((pi.sum(axis=1) + EPSILON) / (pv.sum(axis=1) + EPSILON))
    nv = pv / np.maximum(pv.sum(axis=1, keepdims=True), EPSILON)
    ni = pi / np.maximum(pi.sum(axis=1, keepdims=True), EPSILON)
    overlap = np.minimum(nv, ni).sum(axis=1)
    # the frequency bins that hold most of the vocal energy
    energy = pv.sum(axis=0)
    order = np.argsort(energy)[::-1]
    cutoff = MAIN_BAND_FRACTION * max(float(energy.sum()), EPSILON)
    main = np.zeros_like(energy, dtype=bool)
    main[order[: max(1, int(np.searchsorted(np.cumsum(energy[order]), cutoff)) + 1)]] = True
    out = {
        "mask_db": _db(ei, ev),
        "vocal_dbfs": float(10.0 * math.log10(ev + EPSILON)),
        "instrumental_dbfs": float(10.0 * math.log10(ei + EPSILON)),
        "spectral_overlap": float(np.mean(overlap)),
        "spectral_overlap_max": float(np.max(overlap)),
        "main_vocal_band_mask_db": _db(pi[:, main].sum(), pv[:, main].sum()),
        "mask_variability": float(np.std(ratio)),
        "mask_frame_max": float(np.max(ratio)),
        "mask_frame_p90": float(np.quantile(ratio, 0.9)),
        "mask_frame_gt0_fraction": float(np.mean(ratio > 0.0)),
    }
    for index, (low, high) in enumerate(BANDS_HZ):
        band = (frequencies >= float(low)) & (frequencies < min(float(high), rate / 2 + 1))
        out[f"band{index}_mask_db"] = _db(pi[:, band].sum(), pv[:, band].sum())
    return out


KEYS = tuple(_ear(np.zeros(N_FFT), np.zeros(N_FFT), 44100))


def _interval(vocals: np.ndarray, instrumental: np.ndarray, rate: int, start: float, end: float) -> dict[str, float]:
    begin = max(0, int(math.floor(start * rate)))
    finish = min(len(vocals), len(instrumental), int(math.ceil(end * rate)))
    if finish <= begin:
        raise ValueError(f"empty interval {start}..{end}")
    ears = {ear: _ear(vocals[begin:finish, i], instrumental[begin:finish, i], rate) for i, ear in enumerate(EARS)}
    better = "right" if ears["right"]["mask_db"] < ears["left"]["mask_db"] else "left"
    out = {"mask_better_ear_is_right": float(better == "right")}
    for key in KEYS:
        left, right = ears["left"][key], ears["right"][key]
        out.update({f"{key}_left": left, f"{key}_right": right, f"{key}_mean": (left + right) / 2.0,
                    f"{key}_lr_absdiff": abs(left - right), f"{key}_better": ears[better][key]})
    return out


def _coverage(samples: int, rate: int, start: float, end: float) -> dict[str, float]:
    """The part of the interval that exists in a stem of ``samples`` samples."""
    first = max(0, int(math.floor(start * rate)))
    last = max(0, int(math.ceil(end * rate)))
    if end <= start or last <= first:
        return {"valid": 0.0, "clipped": 1.0, "requested_samples": 0.0, "observed_samples": 0.0,
                "observed_seconds": 0.0, "observed_fraction": 0.0}
    observed = max(0, min(samples, last) - min(samples, first))
    requested = max(1, last - first)
    return {"valid": float(observed > 0), "clipped": float(observed < requested),
            "requested_samples": float(requested), "observed_samples": float(observed),
            "observed_seconds": float(observed / rate), "observed_fraction": float(observed / requested)}


def _stems(work: Work, source: str, signal_id: str) -> tuple[np.ndarray, np.ndarray, int]:
    vocals, rate = sf.read(work.stem(source, signal_id), always_2d=True, dtype="float32")
    instrumental, other = sf.read(work.stem(source, signal_id, "instrumental"), always_2d=True, dtype="float32")
    if rate != other or vocals.shape[1] != 2 or instrumental.shape[1] != 2:
        raise ValueError(f"stems do not match: {source} {signal_id}")
    length = min(len(vocals), len(instrumental))
    return vocals[:length], instrumental[:length], int(rate)


def masking_rows(work: Work, signal: Signal, aligned: list[dict], teacher: list[dict]) -> list[dict]:
    """``aligned``: word records of the Audio1 alignment; ``teacher``: word records of the teacher-forced pass."""
    v1, i1, rate = _stems(work, "audio1", signal.signal_id)
    v2, i2, rate2 = _stems(work, "audio2", signal.signal_id)
    if rate != rate2:
        raise ValueError(f"stem sample rates differ: {signal.signal_id}")
    rows = []
    for word, entropy in zip(aligned, teacher, strict=True):
        start, end = float(word["start_time"]), float(word["end_time"])
        valid = word["alignment_status"] != "failed"
        row = {
            "start_time": start, "end_time": end, "word_duration": float(word["duration_seconds"]),
            "word_position": float(word["word_index"] / max(len(aligned) - 1, 1)),
            "alignment_confidence": float(word["alignment_confidence"]),
            "alignment_valid": float(valid), "alignment_strict_ok": float(word["alignment_status"] == "ok"),
            "entropy_better_mean": float(entropy["better_entropy_mean"]),
            "entropy_better_max": float(entropy["better_entropy_max"]),
            "entropy_left_mean": float(entropy["left_entropy_mean"]),
            "entropy_right_mean": float(entropy["right_entropy_mean"]),
        }
        cover1, cover2 = _coverage(len(v1), rate, start, end), _coverage(len(v2), rate, start, end)
        use1 = valid and cover1["valid"] > 0.5
        use2 = use1 and cover2["valid"] > 0.5
        a1 = _interval(v1, i1, rate, start, end) if use1 else None
        a2 = _interval(v2, i2, rate, start, end) if use2 else None
        row.update({f"a1_interval_{key}": value for key, value in cover1.items()})
        row.update({f"a2_interval_{key}": value for key, value in cover2.items()})
        names = ["mask_better_ear_is_right"] + [f"{key}_{kind}" for key in KEYS
                                                 for kind in ("left", "right", "mean", "lr_absdiff", "better")]
        for name in names:
            row[f"a1_{name}"] = a1[name] if use1 else 0.0
            row[f"a2_{name}"] = a2[name] if use2 else 0.0
            row[f"delta_a1_minus_a2_{name}"] = a1[name] - a2[name] if use2 else 0.0
        rows.append({f"masking_{key}": value for key, value in row.items()})
    return rows
