"""Token uncertainty (153): entropy and negative log-likelihood of the lyrics (teacher forced) and of free decodes.

Series: Whisper-large-v3 and Qwen3-ASR with the lyrics forced, Qwen3-ASR and Parakeet decodes, all of Audio1.
Every statistic is computed per ear and averaged.

Reads   WORK/speech/teacher_forced/{whisper_large_v3,qwen3_asr}.json
        WORK/speech/transcripts/{qwen3_asr,parakeet_tdt}/audio1.json
Writes  WORK/clip_features/asr_uncertainty.npz     (columns unc_*)
Environment: main.
"""
from __future__ import annotations

import json
import math

import numpy as np

from shared.workdir import parse_work
from clip_features.asr_common import EARS, save_rows, transcripts

QUANTILES = (0.50, 0.75, 0.90, 0.95)
ENTROPY_STATS = ("mean", "std", "median", "min", "max", "p75", "p90", "p95", "coefficient_of_variation")
DECODE_STATS = ("p75", "p90", "p95", "coefficient_of_variation")      # the other statistics are ASR record scalars
NLL_STATS = ("mean", "median", "std", "max", "p75", "p90", "p95", "total",
             "target_probability_mean", "target_probability_min", "target_top1_accuracy")
LOCAL_STATS = ("top3_mean", "top10_percent_mean", "top20_percent_mean", "high_ratio", "temporal_variation",
               "adjacent_absdiff_mean", "adjacent_absdiff_std", "adjacent_absdiff_max", "max_high_run",
               "high_run_count", "worst_window3_mean", "worst_window5_mean", "worst_window5_minus_mean")


def entropy_stats(v: np.ndarray) -> dict[str, float]:
    median, p75, p90, p95 = np.quantile(v, QUANTILES)
    mean, std = v.mean(), v.std()
    return {"mean": mean, "std": std, "median": median, "min": v.min(), "max": v.max(), "p75": p75, "p90": p90,
            "p95": p95, "coefficient_of_variation": std / mean if mean > 0 else 0.0}


def nll_stats(v: np.ndarray, top1: np.ndarray, top5: np.ndarray | None) -> dict[str, float]:
    median, p75, p90, p95 = np.quantile(v, QUANTILES)
    probability = np.exp(-v)
    out = {"mean": v.mean(), "median": median, "std": v.std(), "max": v.max(), "p75": p75, "p90": p90, "p95": p95,
           "total": v.sum(), "target_probability_mean": probability.mean(), "target_probability_min": probability.min(),
           "target_top1_accuracy": top1.mean()}
    if top5 is not None:
        out["target_top5_accuracy"] = top5.mean()
    return out


def local_stats(v: np.ndarray) -> dict[str, float]:
    """Peaks, runs above mean + std and short windows of a series."""
    def top_mean(fraction: float) -> float:
        count = max(1, int(np.ceil(len(v) * fraction)))
        return np.mean(np.partition(v, len(v) - count)[-count:])

    def worst_window(width: int) -> float:
        width = min(width, len(v))
        return np.max(np.convolve(v, np.ones(width) / width, mode="valid"))

    high = v > v.mean() + v.std()
    step = np.abs(np.diff(v))
    longest = runs = current = 0
    for value in high:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            runs += current > 0
            current = 0
    runs += current > 0
    return {"top3_mean": top_mean(min(1.0, 3.0 / len(v))), "top10_percent_mean": top_mean(0.10),
            "top20_percent_mean": top_mean(0.20), "high_ratio": high.mean(),
            "temporal_variation": np.mean(np.diff(v) ** 2) if len(v) > 1 else 0.0,
            "adjacent_absdiff_mean": step.mean() if len(step) else 0.0,
            "adjacent_absdiff_std": step.std() if len(step) else 0.0,
            "adjacent_absdiff_max": step.max() if len(step) else 0.0,
            "max_high_run": float(longest), "high_run_count": float(runs),
            "worst_window3_mean": worst_window(3), "worst_window5_mean": worst_window(5),
            "worst_window5_minus_mean": worst_window(5) - v.mean()}


def series(values) -> np.ndarray | None:
    return None if values is None or not len(values) else np.asarray(values, dtype=np.float64)


def per_ear(tokens: list[dict], entropy: str, logprob: str, top1: str, top5: str | None) -> dict:
    logs = series([t[logprob] for t in tokens])
    return {"entropy": series([t[entropy] for t in tokens]), "nll": None if logs is None else -logs,
            "top1": series([t[top1] for t in tokens]), "top5": series([t[top5] for t in tokens]) if top5 else None}


def decoded(item: dict) -> dict:
    logs = series(item.get("token_logprobs"))
    return {"entropy": series(item.get("token_entropy_nats")), "nll": None if logs is None else -logs}


def fused(ears: list[dict], metric: str, function, names, references: bool = False) -> list[float]:
    """Mean over the ears of each statistic of one series; NaN if an ear has no tokens."""
    if any(ear[metric] is None for ear in ears):
        return [math.nan] * len(names)
    values = [function(ear[metric], ear["top1"], ear["top5"]) if references else function(ear[metric]) for ear in ears]
    return [float(np.asarray([values[0][n], values[1][n]], dtype=np.float64).mean()) for n in names]


def features(sources: dict[str, list[dict]]) -> dict[str, float]:
    out: dict[str, float] = {}

    def add(prefix: str, source: str, metric: str, function, names, references: bool = False) -> None:
        values = fused(sources[source], metric, function, names, references)
        out.update({f"{prefix}_{n}": v for n, v in zip(names, values)})

    for model in ("whisper", "qwen"):
        add(f"unc_{model}_tf_entropy", f"{model}_tf", "entropy", entropy_stats, ENTROPY_STATS)
        nll_names = NLL_STATS + (("target_top5_accuracy",) if model == "qwen" else ())    # no top-5 for Whisper
        add(f"unc_{model}_tf_nll", f"{model}_tf", "nll", nll_stats, nll_names, references=True)
    for model in ("qwen", "parakeet"):
        add(f"unc_{model}_decode_entropy", f"{model}_decode", "entropy", entropy_stats, DECODE_STATS)
    for source in ("whisper_tf", "qwen_tf", "qwen_decode", "parakeet_decode"):
        for metric in ("entropy", "nll"):
            add(f"unc_{source}_{metric}_local", source, metric, local_stats, LOCAL_STATS)
    return out


def main() -> None:
    work = parse_work(__doc__).work
    forced = {name: json.loads((work.root / "speech" / "teacher_forced" / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("whisper_large_v3", "qwen3_asr")}
    qwen = transcripts(work, "qwen3_asr", "audio1")
    parakeet = transcripts(work, "parakeet_tdt", "audio1")
    rows = []
    for signal in work.signals():
        sid = signal.signal_id
        whisper_tokens = forced["whisper_large_v3"][sid]["teacher_forced"]["tokens"]
        rows.append(features({
            "whisper_tf": [per_ear(whisper_tokens, f"{ear}_entropy", f"{ear}_logprob", f"{ear}_target_is_top1", None)
                           for ear in EARS],
            "qwen_tf": [per_ear(forced["qwen3_asr"][sid]["ears"][ear]["tokens"], "entropy", "logprob",
                                "target_is_top1", "target_is_top5") for ear in EARS],
            "qwen_decode": [decoded(qwen[sid]["ears"][ear]) for ear in EARS],
            "parakeet_decode": [decoded(parakeet[sid]["ears"][ear]) for ear in EARS],
        }))
    save_rows(work, "asr_uncertainty", rows)


if __name__ == "__main__":
    main()
