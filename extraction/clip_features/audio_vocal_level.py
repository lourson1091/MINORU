"""Vocal-to-accompaniment ratio (VAR) and vocal activity of the separated stems, and the lyric rate (env: main).

a1 / a2 = stems of audio1 / audio2. VAR is the level of the vocal stem over the accompaniment stem, frame by frame.

Reads  WORK/inputs.json, WORK/stems/{audio1,audio2}/<id>/{vocals,instrumental}
       the CMU pronouncing dictionary (see word_features/lyrics.py)
Writes WORK/clip_features/audio_vocal_level.npz   columns sep_var::, sep_activity::
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from clip_features.audio_common import group_path, model_columns, save_group
from shared.audio import read_stereo
from shared.workdir import Signal, Work, parse_work
from word_features.lyrics import CMUDICT

FRAME, HOP = 2048, 1024
EPSILON = 1e-12
LOW_DB = (("m10p0", -10.0), ("m5p0", -5.0), ("0p0", 0.0))
RAPID_CHANGE_DB = 6.0
ACTIVE_MIN_DBFS, ACTIVE_ABOVE_FLOOR_DB, ACTIVE_BELOW_PEAK_DB, ACTIVE_MIN_VAR_DB = -55.0, 10.0, 35.0, -20.0
MIN_ACTIVE_SECONDS, FILL_GAP_SECONDS, LONG_INACTIVE_SECONDS = 0.10, 0.15, 2.0
MAX_LAG_SECONDS = 2.0
BANDS_HZ = ((80, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 22050), (500, 4000),
            (1000, 5000))
STEREO = ("clip_energy_ratio_db", "frame_mean_db", "frame_median_db", "frame_std_db", "frame_p10_db", "frame_p25_db",
          "frame_p75_db", "frame_p90_db", "active_mean_db")
ACTIVITY_WORDS = ("activity", "active_seconds", "active_segment", "inactive")
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


# ------------------------------------------------------------------ vocal-to-accompaniment ratio
def _frames(audio: np.ndarray) -> np.ndarray:
    if len(audio) < FRAME:
        audio = np.pad(audio, ((0, FRAME - len(audio)), (0, 0)))
    count = 1 + (len(audio) - FRAME) // HOP
    return audio[np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]].astype(np.float64)


def _runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """(start, end, value) of every run of equal values."""
    starts = np.flatnonzero(np.r_[True, mask[1:] != mask[:-1]])
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(starts, np.r_[starts[1:], len(mask)])]


def _clean(active: np.ndarray, hop_seconds: float) -> np.ndarray:
    """Fill short gaps between active frames, then drop short active runs."""
    out = active.copy()
    for start, end, value in _runs(out):
        if not value and end - start <= max(1, round(FILL_GAP_SECONDS / hop_seconds)) and start > 0 and end < len(out):
            out[start:end] = True
    for start, end, value in _runs(out):
        if value and end - start <= max(1, round(MIN_ACTIVE_SECONDS / hop_seconds)) - 1:
            out[start:end] = False
    return out


def _summary(values: np.ndarray) -> dict[str, float]:
    if not len(values):
        return dict.fromkeys(("mean", "median", "std", "min", "max", "p10", "p25", "p75", "p90"), math.nan)
    return {"mean": values.mean(), "median": np.median(values), "std": values.std(), "min": values.min(), "max": values.max(),
            **{f"p{q}": np.quantile(values, q / 100) for q in (10, 25, 75, 90)}}


def _clip_ratio(vocal: np.ndarray, instrumental: np.ndarray) -> float:
    return 10.0 * math.log10((float(vocal.sum()) + EPSILON) / (float(instrumental.sum()) + EPSILON))


def _scope(vocal: np.ndarray, instrumental: np.ndarray, hop_seconds: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """Features of the frame energies of one ear (or of both), the frame VAR and the active frames."""
    var = 10.0 * np.log10((vocal + EPSILON) / (instrumental + EPSILON))
    change = np.abs(np.diff(var))
    out = {f"frame_{name}_db": value for name, value in _summary(var).items()}
    out["clip_energy_ratio_db"] = _clip_ratio(vocal, instrumental)
    out.update({f"fraction_below_{label}_db": np.mean(var < limit) for label, limit in LOW_DB})
    out["mean_abs_change_db"] = np.mean(change) if len(change) else 0.0
    out["rapid_change_rate_hz"] = np.mean(change >= RAPID_CHANGE_DB) / hop_seconds if len(change) else 0.0
    low = [end - start for start, end, value in _runs(var < LOW_DB[0][1]) if value]
    out["longest_low_var_seconds"] = max(low, default=0) * hop_seconds
    out["lower_decile_mean_db"] = var[var <= np.quantile(var, 0.10)].mean()

    level = 20.0 * np.log10(np.maximum(np.sqrt(vocal), math.sqrt(EPSILON)))
    threshold = max(ACTIVE_MIN_DBFS, float(np.quantile(level, 0.20)) + ACTIVE_ABOVE_FLOOR_DB,
                    float(level.max()) - ACTIVE_BELOW_PEAK_DB)
    active = _clean((level >= threshold) & (var >= ACTIVE_MIN_VAR_DB), hop_seconds)
    runs = _runs(active)
    on, off = ([end - start for start, end, value in runs if value is wanted] for wanted in (True, False))
    summary = _summary(var[active])
    out.update({f"active_{name}_db": summary[name] for name in ("mean", "median", "p10", "p25", "std")})
    out.update({
        "activity_threshold_dbfs": threshold, "vocal_activity_ratio": active.mean(),
        "vocal_active_seconds": active.sum() * hop_seconds, "vocal_activity_segment_count": len(on),
        "mean_active_segment_seconds": np.mean(on) * hop_seconds if on else 0.0,
        "longest_inactive_seconds": max(off, default=0) * hop_seconds,
        "long_inactive_fraction": sum(n for n in off if n * hop_seconds >= LONG_INACTIVE_SECONDS) / len(active),
        "instrumental_dominant_fraction": np.mean(var < 0.0)})
    return out, var, active


def stem_features(vocals: np.ndarray, instrumental: np.ndarray, rate: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Features of one recording (names without the a1_ / a2_ prefix), and the VAR and active frames of both ears together."""
    length = min(len(vocals), len(instrumental))
    window = np.hanning(FRAME)[None, :, None]
    windowed = [_frames(x[:length]) * window for x in (vocals, instrumental)]
    vocal, accompaniment = (np.mean(x**2, axis=1) for x in windowed)
    hop_seconds = HOP / rate
    left, _, _ = _scope(vocal[:, 0], accompaniment[:, 0], hop_seconds)
    right, _, _ = _scope(vocal[:, 1], accompaniment[:, 1], hop_seconds)
    both, var, active = _scope(vocal.mean(axis=1), accompaniment.mean(axis=1), hop_seconds)
    out = {f"var__{scope}__{k}": v for scope, x in (("left", left), ("right", right), ("aggregate", both)) for k, v in x.items()}
    for name in STEREO:
        a, b = left[name], right[name]
        out.update({f"var__stereo__{name}__{k}": v for k, v in (
            ("mean", (a + b) / 2.0), ("left_minus_right", a - b), ("minimum", min(a, b)), ("maximum", max(a, b)),
            ("better_ear", max(a, b)))})

    frequencies = np.fft.rfftfreq(FRAME, 1.0 / rate)
    power = [np.abs(np.fft.rfft(x, axis=1)) ** 2 for x in windowed]
    for low, high in BANDS_HZ:
        band = (frequencies >= low) & (frequencies < min(float(high), rate / 2 + 1.0))
        clip = []
        for index, ear in enumerate(("left", "right")):
            v, i = (p[:, band, index].sum(axis=1) for p in power)
            ratio = 10.0 * np.log10((v + EPSILON) / (i + EPSILON))
            out.update({f"var_band__{low}_{high}__{ear}__{k}_db": value for k, value in _summary(ratio).items()})
            clip.append(_clip_ratio(v, i))
            out[f"var_band__{low}_{high}__{ear}__clip_db"] = clip[-1]
        out[f"var_band__{low}_{high}__stereo__better_ear_db"] = max(clip)
        out[f"var_band__{low}_{high}__stereo__left_minus_right_db"] = clip[0] - clip[1]
    return out, var, active


def aligned_difference(first: np.ndarray, second: np.ndarray, rate: int) -> tuple[np.ndarray, int, float]:
    """Frame-wise difference at the lag with the highest correlation, the lag and the correlation there."""
    length = min(len(first), len(second))
    a, b = first[:length], second[:length]
    maximum = min(length - 1, round(MAX_LAG_SECONDS * rate / HOP))
    correlation = np.correlate((a - a.mean()) / max(a.std(), 1e-8), (b - b.mean()) / max(b.std(), 1e-8), mode="full")
    lag = int(np.argmax(correlation[length - 1 - maximum:length + maximum]) - maximum)
    if lag > 0:
        a, b = a[lag:], b[:-lag]
    elif lag < 0:
        a, b = a[:lag], b[-lag:]
    return a - b, lag, float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() and b.std() else 0.0


# ------------------------------------------------------------------ lyric rate
def load_syllables(path: Path) -> dict[str, int]:
    """{word: number of vowels of its first pronunciation}"""
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("#"):
            word = re.sub(r"\(\d+\)$", "", parts[0].casefold())
            counts.setdefault(word, max(1, sum(re.sub(r"[012]$", "", phone) in VOWELS for phone in parts[1:])))
    return counts


def guess_syllables(word: str) -> int:
    letters = re.sub(r"[^a-z]", "", word)
    count = len(re.findall(r"[aeiouy]+", letters))
    if letters.endswith("e") and not letters.endswith(("le", "ye")) and count > 1:
        count -= 1
    if letters.endswith("ed") and len(letters) > 3 and not letters.endswith(("ted", "ded")) and count > 1:
        count -= 1
    return max(1, count)


def rate_features(prompt: str, seconds: float, active1: float, active2: float, dictionary: dict[str, int]) -> dict[str, float]:
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", prompt.casefold())
    known = [dictionary.get(word) or dictionary.get(word.replace("'", "")) for word in words]
    syllables = sum(count or guess_syllables(word) for word, count in zip(words, known))
    unknown = sum(count is None for count in known)
    return {
        "lyric_word_count": len(words), "lyric_syllable_count": syllables, "cmudict_oov_count": unknown,
        "cmudict_oov_ratio": unknown / max(len(words), 1), "words_per_second_proxy": len(words) / max(seconds, 1e-8),
        "syllables_per_second_proxy": syllables / max(seconds, 1e-8),
        "syllables_per_a1_vocal_active_second_proxy": syllables / max(active1, 1e-8),
        "syllables_per_a2_vocal_active_second_proxy": syllables / max(active2, 1e-8)}


def features(work: Work, signal: Signal, dictionary: dict[str, int]) -> dict[str, float]:
    result, seconds = {}, 0.0
    for short, source in (("a1", "audio1"), ("a2", "audio2")):
        vocals, rate = read_stereo(work.stem(source, signal.signal_id))
        instrumental, _ = read_stereo(work.stem(source, signal.signal_id, "instrumental"), rate)
        result[short] = stem_features(vocals, instrumental, rate)
        seconds = min(len(vocals), len(instrumental)) / rate         # the rate features use the length of audio2
    (a1, var1, active1), (a2, var2, active2) = result["a1"], result["a2"]
    out = {f"a1_{k}": v for k, v in a1.items()} | {f"a2_{k}": v for k, v in a2.items()}
    out.update({f"a1_minus_a2__{k}": a1[k] - a2[k] for k in a1})
    delta, lag, correlation = aligned_difference(var1, var2, rate)
    out.update({f"a1_minus_a2__aligned_frame_var__{k}_db": v for k, v in _summary(delta).items()})
    out["a1_vs_a2__alignment_lag_frames"] = lag
    out["a1_vs_a2__aligned_var_correlation"] = correlation
    length = min(len(active1), len(active2))
    out["a1_vs_a2__activity_agreement"] = np.mean(active1[:length] == active2[:length])
    active = "var__aggregate__vocal_active_seconds"
    named = {f"sep_{'activity' if any(w in k for w in ACTIVITY_WORDS) else 'var'}::{k}": v for k, v in out.items()}
    named.update({f"sep_activity::rate__{k}": v for k, v in
                  rate_features(signal.prompt, seconds, a1[active], a2[active], dictionary).items()})
    return named


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_vocal_level").is_file():
        return
    dictionary = load_syllables(Path(work.paths().get("cmudict", CMUDICT)))
    rows = [features(work, signal, dictionary) for signal in work.signals()]
    save_group(work, "audio_vocal_level", model_columns("sep_var::", "sep_activity::"), rows)


if __name__ == "__main__":
    main()
