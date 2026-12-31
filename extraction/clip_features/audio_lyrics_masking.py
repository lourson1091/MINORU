"""Clip summaries of how the accompaniment masks the vocals, and of the teacher-forced Whisper scores of the lyrics.

Reads  WORK/inputs.json, WORK/stems/{audio1,audio2}/<id>/{vocals,instrumental}
       WORK/speech/alignment/audio1_vocals.json, WORK/speech/teacher_forced/whisper_large_v3.json
Writes WORK/clip_features/audio_lyrics_masking.npz   columns lme_static:: (masking), tf_word:: (scores), lyric_* (text)
Environment: main.
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np

from clip_features.audio_common import csv_round_trip, group_path, model_columns, save_group
from shared.workdir import Signal, Work, parse_work
from word_features.masking import _interval, _stems, masking_rows

MASKING = ("mask_db_left", "mask_db_right", "mask_db_mean", "mask_db_lr_absdiff", "mask_db_better",
           "spectral_overlap_better", "main_vocal_band_mask_db_better", "mask_variability_better", "mask_frame_p90_better",
           "band0_mask_db_better", "band1_mask_db_better", "band2_mask_db_better")
BETTER_EAR = "mask_better_ear_is_right"
WORD_VALUES = ("entropy_better_mean", "entropy_better_max", "entropy_left_mean", "entropy_right_mean",
               "alignment_confidence", "word_duration", "word_position")
STATISTICS = ("mean", "std", "min", "max", "p10", "p25", "median", "p75", "p90")
NOT_SCORES = {"word_index", "word", "token_count", "better_ear"}
TOKEN_SCORES = tuple(f"{c}_{k}" for c in ("left", "right", "silence") for k in ("logprob", "entropy", "target_minus_top1_logprob")
                     ) + ("left_audio_delta_logprob", "right_audio_delta_logprob")
LOW_PROBABILITIES = (0.05, 0.1, 0.2, 0.5)


def distribution(values: list[float], prefix: str) -> dict[str, float]:
    if not len(values):
        return {f"{prefix}__{name}": 0.0 for name in STATISTICS}
    a = np.asarray(values, dtype=float)
    p10, p25, median, p75, p90 = np.quantile(a, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {f"{prefix}__{name}": float(value) for name, value in
            zip(STATISTICS, (a.mean(), a.std(), a.min(), a.max(), p10, p25, median, p75, p90))}


def fraction(flags: list[float]) -> float:
    return float(np.mean(flags)) if len(flags) else 0.0


def masking_features(work: Work, signal: Signal, aligned: list[dict], teacher: list[dict]) -> dict[str, float]:
    clip = {}
    for short, source in (("a1", "audio1"), ("a2", "audio2")):
        vocals, instrumental, rate = _stems(work, source, signal.signal_id)
        clip[short] = _interval(vocals, instrumental, rate, 0.0, len(vocals) / rate)
    clip["delta_a1_minus_a2"] = {key: clip["a1"][key] - value for key, value in clip["a2"].items()}
    words = [{key.removeprefix("masking_"): value for key, value in row.items()}
             for row in masking_rows(work, signal, aligned, teacher)]
    usable = [w for w in words if w["alignment_valid"] > 0.5 and w["a1_interval_valid"] > 0.5]
    usable2 = [w for w in usable if w["a2_interval_valid"] > 0.5]

    out = {f"lm1__global__a1_{key}": clip["a1"][key] for key in (*MASKING, BETTER_EAR)}
    out.update({"lm2__word_count": len(words), "lm2__valid_word_count": len(usable),
                "lm2__valid_word_fraction": len(usable) / len(words),
                "lm2__strict_ok_word_fraction": fraction([w["alignment_strict_ok"] for w in words]),
                "lm2__better_ear_right_fraction": fraction([w[f"a1_{BETTER_EAR}"] for w in usable])})
    for key in MASKING:
        out.update(distribution([w[f"a1_{key}"] for w in usable], f"lm2__a1_{key}"))
    for key in WORD_VALUES:
        out.update(distribution([w[key] for w in usable], f"lm3__aligned__{key}"))
    out.update({"lm6__a2_valid_word_count": len(usable2), "lm6__a2_missing_word_count": len(usable) - len(usable2),
                "lm6__a2_valid_word_fraction": len(usable2) / len(usable) if usable else 0.0,
                "lm6__a2_clipped_word_fraction": fraction([w["a2_interval_clipped"] for w in usable])})
    for key in ("a2_interval_observed_seconds", "a2_interval_observed_fraction"):
        out.update(distribution([w[key] for w in usable], f"lm6__{key}"))
    for prefix in ("a2", "delta_a1_minus_a2"):
        for key in MASKING:
            out.update(distribution([w[f"{prefix}_{key}"] for w in usable2], f"lm6__{prefix}_{key}"))
        out.update({f"lm6__global__{prefix}_{key}": clip[prefix][key] for key in (*MASKING, BETTER_EAR)})
    return out


def score_features(words: list[dict], tokens: list[dict]) -> dict[str, float]:
    out = {"tf_word_count": len(words), "tf_token_count": len(tokens), "tf_tokens_per_word": len(tokens) / len(words)}
    for key, value in words[0].items():
        if key not in NOT_SCORES and isinstance(value, (int, float)):
            out.update(distribution([w[key] for w in words], f"tf_word__{key}"))
    for condition in ("left", "right", "better"):
        probability = np.exp([w[f"{condition}_logprob_min"] for w in words])
        for limit in LOW_PROBABILITIES:
            name = f"tf_word__{condition}_low_probability_le_{str(limit).replace('.', 'p')}_fraction"
            out[name] = float(np.mean(probability <= limit))
    for key in TOKEN_SCORES:
        out.update(distribution([t[key] for t in tokens], f"tf_token__{key}"))
    return out


def lyric_features(words: list[str]) -> dict[str, float]:
    lengths = np.array([len(w) for w in words], dtype=float)
    syllables = np.array([max(len(re.findall(r"[aeiouy]+", w.lower())), 1) for w in words], dtype=float)
    counts = Counter(words)
    return {"n_chars": lengths.sum(), "mean_word_len": lengths.mean(), "std_word_len": lengths.std(),
            "max_word_len": lengths.max(), "long_word_ratio": (lengths >= 7).mean(), "est_syllables": syllables.sum(),
            "syllables_per_word": syllables.mean(), "unique_word_ratio": len(counts) / len(words),
            "repeated_word_ratio": sum(n > 1 for n in counts.values()) / len(words)}


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_lyrics_masking").is_file():
        return
    speech = work.root / "speech"
    aligned = json.loads((speech / "alignment" / "audio1_vocals.json").read_text(encoding="utf-8"))
    teacher = json.loads((speech / "teacher_forced" / "whisper_large_v3.json").read_text(encoding="utf-8"))
    rows = []
    for signal in work.signals():
        scores = teacher[signal.signal_id]["teacher_forced"]
        masking = masking_features(work, signal, aligned[signal.signal_id]["words"], scores["words"])
        row = {f"lme_static::{k}": csv_round_trip(v) for k, v in masking.items()}
        row.update({f"tf_word::{k}": csv_round_trip(v) for k, v in score_features(scores["words"], scores["tokens"]).items()})
        row.update({f"lyric_{k}": v for k, v in lyric_features(signal.words).items()})
        rows.append(row)
    save_group(work, "audio_lyrics_masking", model_columns("lme_static::", "tf_word::", "lyric_"), rows)


if __name__ == "__main__":
    main()
