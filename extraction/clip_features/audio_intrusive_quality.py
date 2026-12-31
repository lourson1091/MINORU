"""Quality of one recording against a reference: STOI, eSTOI, PESQ, HASPI v2 and HASQI v2 (env: main, CPU).

Every ear is compared with the same ear of the reference at 16 kHz after delay compensation (asr_acoustic.align).
    r0 audio1 against audio2                     r1 audio1 against the audio2 vocal stem
    r2 audio2 against the audio2 vocal stem      r3 the audio1 vocal stem against the audio2 vocal stem
    p1, p2: the pairs of r0 and r1, scored with HASPI / HASQI for a normal-hearing audiogram
HASPI and HASQI (pyclarity) add unseeded random noise, so their values change slightly from run to run.

Reads  WORK/inputs.json, WORK/stems/{audio1,audio2}/<id>/{vocals,quality.json}, pyclarity (paths.json clarity_source)
Writes WORK/clip_features/audio_intrusive_quality.npz   columns aq_reference::, aq_haspi_hasqi::
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from clip_features.asr_acoustic import RATE, align, intrusive, load
from clip_features.audio_common import EARS, group_path, model_columns, save_group
from shared.workdir import Signal, Work, parse_work

CONDITIONS = {"r0": ("audio2", "audio1"), "r1": ("vocal2", "audio1"), "r2": ("vocal2", "audio2"), "r3": ("vocal2", "vocal1")}
PAIRS = {"p1": "r0", "p2": "r1"}
METRICS = ("stoi", "estoi", "pesq")
AUDIOGRAM_HZ = (250, 500, 1000, 2000, 4000, 6000)
LEVEL_DB_SPL = 65.0
HASPI_NAMES = ("", *(f"_modulation_{i:02d}" for i in range(10)))
HASQI_NAMES = ("", "_nonlinear", "_linear", "_cepstral_correlation", "_bm_sync5", "_delta_loudness", "_delta_slope")
WORKERS = 4


def difference(a: float, b: float) -> float:
    return a - b if math.isfinite(a) and math.isfinite(b) else math.nan


def reference_scores(aligned: dict[tuple[str, int], dict]) -> dict[str, float]:
    out, views = {}, {}
    for condition in CONDITIONS:
        for i, ear in enumerate("lr"):
            a = aligned[condition, i]
            out.update({f"ref_{condition}_{ear}_lag_ms": 1000.0 * a["lag"] / RATE,
                        f"ref_{condition}_{ear}_alignment_correlation": a["correlation"],
                        f"ref_{condition}_{ear}_overlap_seconds": a["reference"].size / RATE,
                        f"ref_{condition}_{ear}_alignment_invalid": float(not a["usable"])})
        for metric in METRICS:
            left, right = (intrusive(metric, aligned[condition, i]) for i in range(2))
            known = [v for v in (left, right) if math.isfinite(v)]
            values = {"l": left, "r": right, "mean": np.mean(known) if known else math.nan,
                      "best": max(known, default=math.nan), "worst": min(known, default=math.nan),
                      "l_minus_r": difference(left, right), "abs_l_minus_r": abs(difference(left, right))}
            views[condition, metric] = values
            out.update({f"ref_{condition}_{view}_{metric}": v for view, v in values.items()})
            out.update({f"ref_{condition}_{ear}_{metric}_missing": float(math.isnan(values[ear])) for ear in "lr"})
            out[f"ref_{condition}_stereo_missing_{metric}"] = float(len(known) < 2)
    for metric in METRICS:
        for other in ("r2", "r0"):
            for view, value in views["r1", metric].items():
                delta = difference(value, views[other, metric][view])
                out[f"ref_delta_r1_minus_{other}_{view}_{metric}"] = delta
                out[f"ref_delta_abs_r1_minus_{other}_{view}_{metric}"] = abs(delta)
                out[f"ref_delta_r1_minus_{other}_{view}_{metric}_missing"] = float(math.isnan(delta))
    return out


def stem_quality(work: Work, signal: Signal) -> dict[str, float]:
    """Level and reconstruction error of the vocal stems, from the separation step."""
    out = {}
    for prefix, source in (("vocal_a1", "audio1"), ("vocal_a2", "audio2")):
        quality = json.loads((work.stem(source, signal.signal_id).parent / "quality.json").read_text(encoding="utf-8"))
        whole, checks = quality["vocals"]["aggregate"], quality.get("validation", {})
        level = 20.0 * math.log10(max(checks.get("vocals_rms", whole["rms"]), 1e-12))
        silence = checks.get("vocals_silence_ratio", whole["silence_ratio_abs_le_1e-4"])
        delta = quality["relations"]["duration_delta_vocals_minus_input_seconds"]
        error = quality["relations"]["reconstruction_rmse"]
        out.update({f"{prefix}_{k}": float(v) for k, v in {
            "rms_dbfs": level, "silence_ratio": silence, "duration_delta_seconds": delta, "reconstruction_rmse": error,
            "clipping_ratio": checks.get("vocals_clipping_ratio", whole["clipping_ratio_abs_ge_1"]),
            "finite": quality["vocals"]["finite"], "low_energy_flag": level < -60.0, "mostly_silent_flag": silence > 0.95,
            "sync_invalid_flag": abs(delta) > 1.0 / 44100.0, "reconstruction_warning_flag": error > 1e-4}.items()})
    return out


def _scores(names: tuple[str, ...], compute) -> dict[str, float]:
    try:
        values = np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in compute()])
    except Exception as error:  # noqa: BLE001  (the metrics raise on signals they cannot score)
        print(f"metric not available: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        values = np.full(len(names), math.nan)
    return {name: float(v) if math.isfinite(v) else math.nan for name, v in zip(names, values, strict=True)}


def hearing_scores(audio: dict[str, np.ndarray], aligned: dict[tuple[str, int], dict]) -> dict[str, float]:
    from clarity.evaluator.haspi.haspi import haspi_v2
    from clarity.evaluator.hasqi.hasqi import hasqi_v2
    from clarity.utils.audiogram import Audiogram

    audiogram = Audiogram(levels=np.zeros(len(AUDIOGRAM_HZ)), frequencies=np.array(AUDIOGRAM_HZ, dtype=float))
    out = {}
    for pair, condition in PAIRS.items():
        ears = []
        for i, ear in enumerate(EARS):
            a, qc = aligned[condition, i], f"haspi_hasqi_qc_{pair}_{ear}"
            out.update({f"{qc}_lag_ms": 1000.0 * a["lag"] / RATE, f"{qc}_alignment_correlation": a["correlation"],
                        f"{qc}_overlap_seconds": a["reference"].size / RATE,
                        f"{qc}_alignment_invalid": float(not a["usable"]),
                        f"{qc}_polarity_inverted": float(a["correlation"] < 0.0)})
            for role, source in zip(("reference", "degraded"), CONDITIONS[condition]):
                x = audio[source][i].astype(np.float64)
                level = 20.0 * math.log10(max(math.sqrt(float(np.mean(x**2)) + 1e-12), 1e-12))
                out.update({f"{qc}_{role}_rms_dbfs": level, f"{qc}_{role}_near_silent_flag": float(level < -70.0),
                            f"{qc}_{role}_clipping_ratio": float(np.mean(np.abs(x) >= 0.999)),
                            f"{qc}_{role}_finite_flag": float(np.isfinite(x).all())})
            names = [f"haspi_{pair}{n}" for n in HASPI_NAMES], [f"hasqi_{pair}{n}" for n in HASQI_NAMES]
            if not a["usable"]:
                ears.append(dict.fromkeys([*names[0], *names[1]], math.nan))
                continue
            reference = a["reference"].astype(np.float64)
            degraded = (-a["degraded"] if a["correlation"] < 0.0 else a["degraded"]).astype(np.float64)
            signals = (reference, RATE, degraded, RATE, audiogram)
            ears.append(_scores(names[0], lambda: haspi_v2(*signals, level1=LEVEL_DB_SPL))
                        | _scores(names[1], lambda: hasqi_v2(*signals, equalisation=1, level1=LEVEL_DB_SPL)))
        for name in ears[0]:
            left, right = ears[0][name], ears[1][name]
            known = [v for v in (left, right) if math.isfinite(v)]
            out.update({f"{name}_left": left, f"{name}_right": right, f"{name}_left_missing": float(math.isnan(left)),
                        f"{name}_right_missing": float(math.isnan(right)), f"{name}_mean": np.mean(known) if known else math.nan,
                        f"{name}_min": min(known, default=math.nan), f"{name}_max": max(known, default=math.nan),
                        f"{name}_better_ear": max(known, default=math.nan),
                        f"{name}_absolute_lr_difference": abs(difference(left, right)),
                        f"{name}_stereo_complete": float(len(known) == 2)})
    return out


def features(work: Work, signal: Signal) -> dict[str, float]:
    source = str(work.third_party("clarity_source").parent)             # pyclarity from the pinned checkout
    if source not in sys.path:
        sys.path.insert(0, source)
    files = {"audio1": signal.audio1, "audio2": signal.audio2, "vocal1": work.stem("audio1", signal.signal_id),
             "vocal2": work.stem("audio2", signal.signal_id)}
    audio = {name: load(path)[0] for name, path in files.items()}
    aligned = {(condition, i): align(audio[reference][i], audio[degraded][i])
               for condition, (reference, degraded) in CONDITIONS.items() for i in range(2)}
    reference = reference_scores(aligned) | stem_quality(work, signal)
    hearing = hearing_scores(audio, aligned)
    return {f"aq_reference::{k}": v for k, v in reference.items()} | {f"aq_haspi_hasqi::{k}": v for k, v in hearing.items()}


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_intrusive_quality").is_file():
        return
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(partial(features, work), work.signals()))
    save_group(work, "audio_intrusive_quality", model_columns("aq_reference::", "aq_haspi_hasqi::"), rows)


if __name__ == "__main__":
    main()
