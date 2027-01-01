"""ASR of the unprocessed mixture (Audio2) and its difference to the ASR of Audio1, scored against the lyrics (env: main).

Reads  WORK/inputs.json
       WORK/speech/transcripts/{qwen3_asr,parakeet_tdt}/{audio1,audio2}.json
       WORK/speech/transcripts/qwen3_asr_public/audio1.json   (the Qwen text of Audio1; its token statistics come from qwen3_asr)
Writes WORK/clip_features/audio_asr_mixture.npz   columns a2_qwen::, a2_parakeet::, a2_agreement::, a1_a2_delta::
"""
from __future__ import annotations

import math

import numpy as np

from clip_features.audio_common import (EARS, LENGTH_KEYS, group_path, model_columns, normalize_text, save_group,
                                        text_agreement, transcripts)
from shared.workdir import parse_work

MODELS = {"qwen": "qwen3_asr", "parakeet": "parakeet_tdt"}
STATISTICS = {"token_conf": "token_confidences", "word_conf": "word_confidences", "token_logprob": "token_logprobs",
              "entropy_nats": "token_entropy_nats", "entropy_normalized": "token_entropy_normalized"}
REFERENCE_AGGREGATES = ("reference_wer", "reference_cer", "reference_word_accuracy", "reference_substitution",
                        "reference_deletion", "reference_insertion", "reference_hyp_words", "reference_hyp_chars",
                        "reference_word_length_ratio", "reference_char_length_ratio")
UNCERTAINTY_AGGREGATES = ("token_conf__mean", "token_conf__minimum", "token_conf__median", "word_conf__mean",
                          "token_logprob__mean", "entropy_nats__mean", "entropy_normalized__mean")
DELTA_SUFFIXES = REFERENCE_AGGREGATES + (
    "reference_hyp_chars", "reference_char_length_ratio", "token_conf__mean", "token_conf__minimum",
    "token_conf__maximum", "token_conf__std", "word_conf__mean", "token_logprob__mean", "token_logprob__std",
    "entropy_nats__mean", "entropy_nats__std", "entropy_normalized__mean", "entropy_normalized__p25",
    "entropy_normalized__median", "entropy_normalized__maximum")


def reference_alignment(reference: str, hypothesis: str) -> list[str | None]:
    """The hypothesis word aligned to each reference word (None = deleted); insertions are dropped."""
    ref, hyp = normalize_text(reference).split(), normalize_text(hypothesis).split()
    cost = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    cost[:, 0] = np.arange(len(ref) + 1)
    cost[0, :] = np.arange(len(hyp) + 1)
    back = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int8)
    back[1:, 0] = 1  # deletion
    back[0, 1:] = 2  # insertion
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost[i, j], back[i, j] = cost[i - 1, j - 1], 0
                continue
            choices = (cost[i - 1, j - 1] + 1, cost[i - 1, j] + 1, cost[i, j - 1] + 1)
            operation = int(np.argmin(choices))
            cost[i, j], back[i, j] = choices[operation], operation
    aligned: list[str | None] = [None] * len(ref)
    i, j = len(ref), len(hyp)
    while i or j:
        operation = int(back[i, j])
        if operation == 0:
            aligned[i - 1] = hyp[j - 1]
            i, j = i - 1, j - 1
        elif operation == 1:
            i -= 1
        else:
            j -= 1
    return aligned


def _sequence_statistics(values: list[float] | None, confidence: bool) -> dict[str, float]:
    names = ("mean", "std", "variance", "minimum", "p10", "p25", "median", "p75", "p90", "maximum")
    if not values:
        out = {"available": 0.0, "count": 0.0, **{name: math.nan for name in names}}
        if confidence:
            out.update({f"low_le_{t:g}": math.nan for t in (0.2, 0.5, 0.8)})
        return out
    a = np.asarray(values, dtype=float)
    out = {"available": 1.0, "count": float(len(a)), "mean": float(a.mean()), "std": float(a.std()),
           "variance": float(a.var()), "minimum": float(a.min()), "p10": float(np.quantile(a, 0.10)),
           "p25": float(np.quantile(a, 0.25)), "median": float(np.median(a)), "p75": float(np.quantile(a, 0.75)),
           "p90": float(np.quantile(a, 0.90)), "maximum": float(a.max())}
    if confidence:
        out.update({f"low_le_{t:g}": float(np.mean(a <= t)) for t in (0.2, 0.5, 0.8)})
    return out


def scalar_features(record: dict, reference: str, prefix: str, text_override: dict | None = None) \
        -> tuple[dict[str, float], dict[str, str]]:
    """Features of one decode (both ears) named ``<prefix>__...``, and the text of each ear."""
    out: dict[str, float] = {}
    texts: dict[str, str] = {}
    per_ear: dict[str, dict[str, float]] = {}
    for ear in EARS:
        item = record["ears"][ear]
        text = str(text_override[ear] if text_override else item["text"])
        texts[ear] = text
        values = {f"reference_{k}": v for k, v in text_agreement(reference, text).items()
                  if k not in ("ref_words", "ref_chars")}
        for short, source in STATISTICS.items():
            for k, v in _sequence_statistics(item.get(source), short in ("token_conf", "word_conf")).items():
                values[f"{short}__{k}"] = v
        per_ear[ear] = values
        out.update({f"{prefix}__{ear}__{k}": v for k, v in values.items()})
    for k, v in text_agreement(texts["left"], texts["right"]).items():
        if k not in LENGTH_KEYS:
            out[f"{prefix}__left_right__{k}"] = v
    for name in REFERENCE_AGGREGATES + UNCERTAINTY_AGGREGATES:
        left, right = per_ear["left"][name], per_ear["right"][name]
        pair = np.asarray([left, right], dtype=float)
        finite = np.isfinite(pair)
        values = {"mean": float(np.mean(pair[finite])) if finite.any() else math.nan,
                  "left_minus_right": float(left - right) if finite.all() else math.nan,
                  "absdiff": float(abs(left - right)) if finite.all() else math.nan,
                  "minimum": float(np.min(pair[finite])) if finite.any() else math.nan,
                  "maximum": float(np.max(pair[finite])) if finite.any() else math.nan}
        for operation, value in values.items():
            out[f"{prefix}__ears__{name}__{operation}"] = value
    left_wer, right_wer = per_ear["left"]["reference_wer"], per_ear["right"]["reference_wer"]
    out[f"{prefix}__ears__better_ear_wer"] = float(min(left_wer, right_wer))
    out[f"{prefix}__ears__better_ear_word_accuracy"] = float(max(
        per_ear["left"]["reference_word_accuracy"], per_ear["right"]["reference_word_accuracy"]))
    out[f"{prefix}__ears__better_is_left"] = float(left_wer < right_wer)
    out[f"{prefix}__ears__better_is_right"] = float(right_wer < left_wer)
    return out, texts


def cross_model_agreement(reference: str, qwen: dict, parakeet: dict, prefix: str) -> dict[str, float]:
    """Agreement of the two recognisers, per ear and over the ears."""
    out: dict[str, float] = {}
    per_ear = {}
    words = normalize_text(reference).split()
    for ear in EARS:
        values = {k: v for k, v in text_agreement(qwen[ear], parakeet[ear]).items() if k not in LENGTH_KEYS}
        pairs = list(zip(reference_alignment(reference, qwen[ear]), reference_alignment(reference, parakeet[ear]),
                         words, strict=True))
        n = max(len(words), 1)
        values.update({"both_correct_rate": float(sum(q == p == r for q, p, r in pairs) / n),
                       "both_agree_wrong_rate": float(sum(q == p and q != r for q, p, r in pairs) / n),
                       "exactly_one_correct_rate": float(sum((q == r) ^ (p == r) for q, p, r in pairs) / n)})
        per_ear[ear] = values
        out.update({f"{prefix}__{ear}__qwen_parakeet_{k}": v for k, v in values.items()})
    for name in per_ear["left"]:
        left, right = per_ear["left"][name], per_ear["right"][name]
        for operation, value in (("mean", (left + right) / 2.0), ("left_minus_right", left - right),
                                 ("minimum", min(left, right)), ("maximum", max(left, right))):
            out[f"{prefix}__ears__qwen_parakeet_{name}__{operation}"] = float(value)
    return out


def delta_features(a1: dict, a2: dict, a1_text: dict, a2_text: dict, short: str) -> dict[str, float]:
    """Audio1 minus Audio2."""
    prefix = f"a1_minus_a2__{short}"
    out: dict[str, float] = {}
    per_ear = {}
    for ear in EARS:
        values = {}
        for suffix in DELTA_SUFFIXES:
            left, right = a1[f"a1__{short}__{ear}__{suffix}"], a2[f"a2__{short}__{ear}__{suffix}"]
            value = float(left - right) if math.isfinite(left) and math.isfinite(right) else math.nan
            out[f"{prefix}__{ear}__{suffix}"] = values[suffix] = value
        for k, v in text_agreement(a1_text[ear], a2_text[ear]).items():
            if k not in LENGTH_KEYS:
                out[f"{prefix}__{ear}__transcript_{k}"] = v
        per_ear[ear] = values
    for suffix in DELTA_SUFFIXES:
        left, right = per_ear["left"][suffix], per_ear["right"][suffix]
        pair = np.asarray([left, right], dtype=float)
        finite = np.isfinite(pair)
        out[f"{prefix}__ears__{suffix}__mean"] = float(np.mean(pair[finite])) if finite.any() else math.nan
        out[f"{prefix}__ears__{suffix}__left_minus_right"] = float(left - right) if finite.all() else math.nan
        out[f"{prefix}__ears__{suffix}__minimum"] = float(np.min(pair[finite])) if finite.any() else math.nan
        out[f"{prefix}__ears__{suffix}__maximum"] = float(np.max(pair[finite])) if finite.any() else math.nan
    a1_left, a1_right = (a1[f"a1__{short}__{ear}__reference_wer"] for ear in EARS)
    a2_left, a2_right = (a2[f"a2__{short}__{ear}__reference_wer"] for ear in EARS)
    a1_choice = -1 if a1_left < a1_right else 1 if a1_right < a1_left else 0
    a2_choice = -1 if a2_left < a2_right else 1 if a2_right < a2_left else 0
    out[f"{prefix}__better_ear_changed"] = float(a1_choice != a2_choice)
    out[f"{prefix}__a1_better_ear_code"] = float(a1_choice)
    out[f"{prefix}__a2_better_ear_code"] = float(a2_choice)
    out[f"{prefix}__better_ear_wer"] = float(min(a1_left, a1_right) - min(a2_left, a2_right))
    return out


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_asr_mixture").is_file():
        return
    raw = {(short, source): transcripts(work, model, source)
           for short, model in MODELS.items() for source in ("audio1", "audio2")}
    public = transcripts(work, "qwen3_asr_public", "audio1")
    rows = []
    for signal in work.signals():
        sid, reference = signal.signal_id, signal.prompt
        a1, a2, a1_text, a2_text = {}, {}, {}, {}
        for short in MODELS:
            override = {ear: str(public[sid]["ears"][ear]["text"]) for ear in EARS} if short == "qwen" else None
            a1[short], a1_text[short] = scalar_features(raw[short, "audio1"][sid], reference, f"a1__{short}", override)
            a2[short], a2_text[short] = scalar_features(raw[short, "audio2"][sid], reference, f"a2__{short}")
        a1_dual = cross_model_agreement(reference, a1_text["qwen"], a1_text["parakeet"], "a1__dual")
        a2_dual = cross_model_agreement(reference, a2_text["qwen"], a2_text["parakeet"], "a2__dual")
        tables = {"a2_qwen": a2["qwen"], "a2_parakeet": a2["parakeet"], "a2_agreement": a2_dual, "a1_a2_delta": {}}
        for short in MODELS:
            tables["a1_a2_delta"].update(delta_features(a1[short], a2[short], a1_text[short], a2_text[short], short))
        for name, value in a2_dual.items():
            suffix = name.removeprefix("a2__dual")
            tables["a1_a2_delta"][f"a1_minus_a2__dual{suffix}"] = float(a1_dual[f"a1__dual{suffix}"] - value)
        rows.append({f"{table}::{k}": v for table, values in tables.items() for k, v in values.items()})
    save_group(work, "audio_asr_mixture",
               model_columns("a2_qwen::", "a2_parakeet::", "a2_agreement::", "a1_a2_delta::"), rows)


if __name__ == "__main__":
    main()
