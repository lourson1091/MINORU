"""Signal statistics of Audio1 and Audio2 and intrusive quality proxies of Audio1 against Audio2 (177).

Both recordings are read at 16 kHz (polyphase resampling, at most 30 s). a1 = Audio1, a2 = Audio2, l / r = ear.
STOI, extended STOI and wide-band PESQ use the mono mix of Audio2 as reference after delay compensation.

Reads   WORK/inputs.json
Writes  WORK/clip_features/asr_acoustic.npz     (columns acoustic__*)
Environment: main.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags, resample_poly, stft

from shared.workdir import Signal, parse_work
from clip_features.asr_common import save_rows

RATE = 16_000
MAX_SECONDS = 30
FRAME, HOP = 512, 256
SILENCE_DBFS = -50.0
MAX_LAG_MS = 250.0
MIN_CORRELATION = 0.05
MIN_OVERLAP_SECONDS = 0.5
CHANNELS = (("l", 0), ("r", 1))
DELTAS = ("rms_dbfs", "peak_dbfs", "crest_db", "dynamic_range_db", "silence_ratio", "spectral_centroid_hz_mean",
          "spectral_bandwidth_hz_mean", "spectral_rolloff85_hz_mean", "spectral_flatness_mean",
          "spectral_entropy_mean", "band_ratio_0_500", "band_ratio_500_2000", "band_ratio_2000_nyquist")


def db(value: float) -> float:
    return float(20.0 * math.log10(max(float(value), 1e-12)))


def finite(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else math.nan


def load(path: Path) -> tuple[np.ndarray, int, float, bool]:
    """(2, samples) float32 at 16 kHz, source rate, source duration, whether it was cut."""
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] != 2:
        raise ValueError(f"expected two channels: {path}")
    duration = audio.shape[0] / source_rate
    if source_rate != RATE:
        divisor = math.gcd(int(source_rate), RATE)
        audio = resample_poly(audio, RATE // divisor, int(source_rate) // divisor, axis=0)
    truncated = audio.shape[0] > MAX_SECONDS * RATE
    audio = np.asarray(audio[:MAX_SECONDS * RATE].T, dtype=np.float32)
    if not np.isfinite(audio).all():
        raise ValueError(f"non-finite samples: {path}")
    return audio, int(source_rate), float(duration), bool(truncated)


def channel_features(channel: np.ndarray) -> dict[str, float]:
    audio = np.asarray(channel, dtype=np.float64)
    rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
    peak = float(np.max(np.abs(audio)))
    padded = np.pad(audio, (0, max(0, FRAME - audio.size)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]
    frame_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12), 1e-12))

    frequencies, _, spectrum = stft(audio, fs=RATE, window="hann", nperseg=FRAME, noverlap=FRAME - HOP,
                                    boundary=None, padded=False)
    power = np.square(np.abs(spectrum), dtype=np.float64) + 1e-18
    energy = power.sum(axis=0) + 1e-18
    distribution = power / energy[np.newaxis, :]
    centroid = (frequencies[:, np.newaxis] * distribution).sum(axis=0)
    bandwidth = np.sqrt((np.square(frequencies[:, np.newaxis] - centroid[np.newaxis, :]) * distribution).sum(axis=0))
    rolloff = frequencies[np.argmax(np.cumsum(power, axis=0) >= 0.85 * energy[np.newaxis, :], axis=0)]
    flatness = np.exp(np.mean(np.log(power), axis=0)) / np.mean(power, axis=0)
    entropy = -np.sum(distribution * np.log(distribution + 1e-18), axis=0)
    entropy /= math.log(max(2, distribution.shape[0]))
    flux = (np.sqrt(np.mean(np.diff(distribution, axis=1) ** 2, axis=0))
            if distribution.shape[1] > 1 else np.asarray([0.0]))
    mean_power = power.mean(axis=1)
    total_power = float(mean_power.sum() + 1e-18)

    def band(low: float, high: float) -> float:
        return float(mean_power[(frequencies >= low) & (frequencies < high)].sum() / total_power)

    out = {"duration_seconds": float(audio.size / RATE), "rms_dbfs": db(rms), "peak_dbfs": db(peak),
           "crest_db": db(peak / max(rms, 1e-12)), "dc_offset": finite(np.mean(audio)),
           "clipping_ratio": finite(np.mean(np.abs(audio) >= 0.999)),
           "zero_crossing_rate": finite(np.mean(audio[1:] * audio[:-1] < 0.0)) if audio.size > 1 else 0.0,
           "frame_rms_db_p10": finite(np.percentile(frame_db, 10)),
           "frame_rms_db_p50": finite(np.percentile(frame_db, 50)),
           "frame_rms_db_p90": finite(np.percentile(frame_db, 90)),
           "dynamic_range_db": finite(np.percentile(frame_db, 90) - np.percentile(frame_db, 10)),
           "silence_ratio": finite(np.mean(frame_db < SILENCE_DBFS)),
           "band_ratio_0_500": band(0.0, 500.0), "band_ratio_500_2000": band(500.0, 2000.0),
           "band_ratio_2000_nyquist": band(2000.0, RATE / 2 + 1.0)}
    for name, values in (("spectral_centroid_hz", centroid), ("spectral_bandwidth_hz", bandwidth),
                         ("spectral_rolloff85_hz", rolloff), ("spectral_flatness", flatness),
                         ("spectral_entropy", entropy), ("spectral_flux", flux)):
        out[f"{name}_mean"] = finite(np.mean(values))
        out[f"{name}_std"] = finite(np.std(values))
    return out


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    length = min(left.size, right.size)
    if length < 2:
        return 0.0
    left = np.array(left[:length], dtype=np.float64)
    right = np.array(right[:length], dtype=np.float64)
    left -= left.mean()
    right -= right.mean()
    denominator = math.sqrt(float(np.sum(left**2) * np.sum(right**2)))
    return float(np.sum(left * right) / denominator) if denominator > 1e-18 else 0.0


def stereo_features(audio: np.ndarray) -> dict[str, float]:
    left, right = (np.asarray(audio[i], dtype=np.float64) for i in (0, 1))

    def rms(x: np.ndarray) -> float:
        return math.sqrt(float(np.mean(x**2)) + 1e-12)

    width = rms(0.5 * (left - right)) / max(rms(0.5 * (left + right)), 1e-12)
    return {"lr_correlation": correlation(left, right), "lr_rms_delta_db": db(rms(left)) - db(rms(right)),
            "side_to_mid_db": db(width), "stereo_width_ratio": float(width)}


def align(reference: np.ndarray, degraded: np.ndarray) -> dict:
    """Delay compensation by cross-correlation at 4 kHz; ``usable`` is False if the pair cannot be compared."""
    max_lag = max(1, int(round(MAX_LAG_MS * RATE / 1000.0)))
    step = RATE // 4000
    ref = np.array(reference[::step], dtype=np.float64)
    deg = np.array(degraded[::step], dtype=np.float64)
    ref -= ref.mean()
    deg -= deg.mean()
    cross = correlate(deg, ref, mode="full", method="fft")
    lags = correlation_lags(deg.size, ref.size, mode="full")
    max_search = max(1, max_lag // step)
    allowed = np.abs(lags) <= max_search
    best = int(lags[allowed][int(np.argmax(np.abs(cross[allowed])))])
    lag = best * step
    if lag > 0:
        degraded = degraded[lag:]
    elif lag < 0:
        reference = reference[-lag:]
    length = min(reference.size, degraded.size)
    reference, degraded = reference[:length], degraded[:length]
    r = correlation(reference, degraded)

    def level(x: np.ndarray) -> float:
        return db(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))

    usable = (abs(best) < max_search and length >= int(round(MIN_OVERLAP_SECONDS * RATE))
              and level(reference) >= -70.0 and level(degraded) >= -70.0 and abs(r) >= MIN_CORRELATION)
    return {"reference": reference, "degraded": degraded, "lag": lag, "correlation": r, "usable": usable}


def log_spectral_distance(reference: np.ndarray, degraded: np.ndarray) -> float:
    if reference.size < FRAME:
        return math.nan
    spectra = [20.0 * np.log10(np.abs(stft(x, nperseg=FRAME, noverlap=FRAME - HOP, boundary=None,
                                              padded=False)[2]) + 1e-7) for x in (reference, degraded)]
    return finite(np.sqrt(np.mean((spectra[1] - spectra[0]) ** 2)))


def change_features(a: dict) -> dict[str, float]:
    reference = np.asarray(a["reference"], dtype=np.float64)
    degraded = np.asarray(a["degraded"], dtype=np.float64)
    out = {"lag_ms": 1000.0 * a["lag"] / RATE, "alignment_correlation": a["correlation"],
           "polarity_inverted": float(a["correlation"] < 0.0), "overlap_seconds": reference.size / RATE}
    if reference.size < 2:
        return out | dict.fromkeys(("rms_change_db", "normalized_error_ratio", "si_sdr_db_proxy",
                                    "log_spectral_distance_db"), math.nan)
    ref_rms = math.sqrt(float(np.mean(reference**2)) + 1e-12)
    deg_rms = math.sqrt(float(np.mean(degraded**2)) + 1e-12)
    error = degraded - reference
    projection = float(np.dot(degraded, reference) / (np.dot(reference, reference) + 1e-12)) * reference
    residual = degraded - projection
    out["rms_change_db"] = db(deg_rms) - db(ref_rms)
    out["normalized_error_ratio"] = finite(math.sqrt(float(np.mean(error**2)) + 1e-12) / max(ref_rms, 1e-12))
    out["si_sdr_db_proxy"] = finite(10.0 * math.log10((float(np.sum(projection**2)) + 1e-12)
                                                      / (float(np.sum(residual**2)) + 1e-12)))
    out["log_spectral_distance_db"] = log_spectral_distance(reference, degraded)
    return out


def intrusive(metric: str, a: dict) -> float:
    """STOI / eSTOI / PESQ of one aligned ear; NaN if it cannot be computed."""
    if not a["usable"]:
        return math.nan
    from pesq import pesq
    from pystoi import stoi

    reference = a["reference"]
    degraded = -a["degraded"] if a["correlation"] < 0.0 else a["degraded"]       # polarity is inaudible
    try:
        if metric == "pesq":
            value = pesq(RATE, np.ascontiguousarray(reference, dtype=np.float32),
                         np.ascontiguousarray(degraded, dtype=np.float32), "wb")
        else:
            value = stoi(np.ascontiguousarray(reference, dtype=np.float64),
                         np.ascontiguousarray(degraded, dtype=np.float64), RATE, extended=metric == "estoi")
    except Exception:  # noqa: BLE001  (PESQ raises on signals without speech)
        return math.nan
    return finite(value)


def features(signal: Signal) -> dict[str, float]:
    audio1, rate1, duration1, cut1 = load(signal.audio1)
    audio2, rate2, duration2, cut2 = load(signal.audio2)
    out = {"a1_source_sample_rate": float(rate1), "a2_source_sample_rate": float(rate2),
           "a1_source_duration_seconds": duration1, "a2_source_duration_seconds": duration2,
           "a1_minus_a2_duration_ms": 1000.0 * (duration1 - duration2),
           "a1_truncated": float(cut1), "a2_truncated": float(cut2)}
    per_channel = {}
    for source, audio in (("a1", audio1), ("a2", audio2)):
        for ear, i in CHANNELS:
            per_channel[source, ear] = channel_features(audio[i])
            out.update({f"{source}_{ear}_{k}": v for k, v in per_channel[source, ear].items()})
        out.update({f"{source}_{k}": v for k, v in stereo_features(audio).items()})
    for ear, i in CHANNELS:
        out.update({f"a1_minus_a2_{ear}_{k}": per_channel["a1", ear][k] - per_channel["a2", ear][k] for k in DELTAS})
    mono = np.asarray(audio2.mean(axis=0), dtype=np.float32)
    for ear, i in CHANNELS:
        aligned = align(mono, audio1[i])
        out.update({f"a1_vs_a2_{ear}_{k}": v for k, v in change_features(aligned).items()})
        for metric in ("stoi", "estoi", "pesq"):
            value = intrusive(metric, aligned)
            out[f"q_{ear}_{metric}_proxy"] = value
            out[f"q_{ear}_{metric}_proxy_missing"] = float(math.isnan(value))
    return {f"acoustic__{k}": v for k, v in out.items()}


def main() -> None:
    work = parse_work(__doc__).work
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(features, work.signals()))
    save_rows(work, "asr_acoustic", rows)


if __name__ == "__main__":
    main()
