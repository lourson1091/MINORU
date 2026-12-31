"""Sentence-level features of the MiMo and MOSS-Audio transcripts (audio1 and the vocal stem of audio2).

Per model: scores against the lyrics and token statistics for each recording and ear; for MiMo also its agreement
with Whisper-large-v3, Qwen3-ASR and Parakeet and between the two recordings.

Reads WORK/speech/transcripts/{mimo_asr,moss_audio,whisper_large_v3,qwen3_asr,parakeet_tdt}/.
In column names a1 = audio1, vo = vocal stem of audio2.
"""
from __future__ import annotations

import math

import numpy as np

from shared.workdir import Signal, Work
from word_features.sources import EARS, transcripts
from word_features.text import align_words, edit_operations, normalize_text

SOURCES = {"a1": "audio1", "vo": "audio2_vocals"}
OTHERS = {"whisper": "whisper_large_v3", "qwen": "qwen3_asr", "parakeet": "parakeet_tdt"}
TOKEN_FIELDS = {"token_conf": "token_confidences", "word_conf": "word_confidences", "token_logprob": "token_logprobs",
                "entropy_nats": "token_entropy_nats", "entropy_normalized": "token_entropy_normalized"}
LOW_CONFIDENCE = 0.5


def _compare(reference: str, hypothesis: str) -> dict[str, float]:
    lhs, rhs = normalize_text(reference), normalize_text(hypothesis)
    ref, hyp = lhs.split(), rhs.split()
    word = edit_operations(ref, hyp)
    char = edit_operations(lhs, rhs)
    union = set(ref) | set(hyp)
    return {
        "wer": float(word["distance"] / max(len(ref), 1)),
        "cer": float(char["distance"] / max(len(lhs), 1)),
        "word_match_rate": float(word["hits"] / max(len(ref), 1)),
        "hyp_words": float(len(hyp)),
        "hyp_chars": float(len(rhs)),
        "insertion": float(word["insertion"]),
        "deletion": float(word["deletion"]),
        "substitution": float(word["substitution"]),
        "word_edit_distance": float(word["distance"]),
        "char_edit_distance": float(char["distance"]),
        "token_jaccard": float(len(set(ref) & set(hyp)) / len(union)) if union else 1.0,
        "exact": float(lhs == rhs),
    }


def _statistics(values: list[float] | None, prefix: str) -> dict[str, float]:
    names = ("mean", "variance", "minimum", "p10", "p25", "median", "maximum", "p75", "p90")
    out = {f"{prefix}__available": float(bool(values))}
    if not values:
        out.update({f"{prefix}__{name}": math.nan for name in names})
        return out
    a = np.asarray(values, dtype=float)
    numbers = (a.mean(), a.var(), a.min(), np.quantile(a, 0.10), np.quantile(a, 0.25), np.median(a), a.max(),
               np.quantile(a, 0.75), np.quantile(a, 0.90))
    out.update({f"{prefix}__{name}": float(value) for name, value in zip(names, numbers)})
    return out


def _source_features(prefix: str, ears: dict, reference: str) -> dict[str, float]:
    """One model on one recording."""
    n = max(len(normalize_text(reference).split()), 1)
    out = {}
    for ear in EARS:
        root, item = f"{prefix}__{ear}", ears[ear]
        for name, value in _compare(reference, str(item["text"])).items():
            out[f"{root}__reference_{name}"] = value
        for name, key in TOKEN_FIELDS.items():
            out.update(_statistics(item.get(key), f"{root}__{name}"))
        confidence = item.get("token_confidences")
        out[f"{root}__token_conf__low_fraction"] = (
            float(np.mean(np.asarray(confidence, float) < LOW_CONFIDENCE)) if confidence else math.nan)
        out[f"{root}__reference_length_ratio"] = out[f"{root}__reference_hyp_words"] / n
        for kind in ("deletion", "substitution", "insertion"):
            out[f"{root}__reference_{kind}_rate"] = out[f"{root}__reference_{kind}"] / n
        out[f"{root}__n_tokens"] = float(len(item.get("token_texts") or []))
    for name, value in _compare(str(ears["left"]["text"]), str(ears["right"]["text"])).items():
        out[f"{prefix}__left_right_{name}"] = value
    for name in ("wer", "cer", "word_match_rate"):
        values = [out[f"{prefix}__{ear}__reference_{name}"] for ear in EARS]
        best, worst = (max, min) if name == "word_match_rate" else (min, max)
        out[f"{prefix}__ear_mean__reference_{name}"] = float(np.mean(values))
        out[f"{prefix}__ear_best__reference_{name}"] = float(best(values))
        out[f"{prefix}__ear_worst__reference_{name}"] = float(worst(values))
    return out


def _hits(reference: str, hypothesis: str) -> np.ndarray:
    ref = normalize_text(reference).split()
    status = align_words(ref, normalize_text(hypothesis).split()).status
    return np.array([s == "hit" for s in status], dtype=bool)


def _cross_features(model: str, texts: dict, others: dict, reference: str, basic: dict) -> dict[str, float]:
    """One model against the other recognisers, and its audio1 against its vocal stem."""
    n = max(len(normalize_text(reference).split()), 1)
    out = {}
    hits = {(source, ear): _hits(reference, texts[source][ear]) for source in SOURCES for ear in EARS}
    pair = ("wer", "cer", "exact", "token_jaccard")
    for source in SOURCES:
        for ear in EARS:
            mine = hits[source, ear]
            correct = [mine]
            for other in OTHERS:
                text = others[other, source][ear]
                theirs = _hits(reference, text)
                correct.append(theirs)
                root = f"{model}__x_{other}__{source}__{ear}"
                agreement = _compare(text, texts[source][ear])
                out.update({f"{root}__pair_{name}": agreement[name] for name in pair})
                out[f"{root}__common_correct"] = float((mine & theirs).sum()) / n
                out[f"{root}__new_only_correct"] = float((mine & ~theirs).sum()) / n
                out[f"{root}__other_only_correct"] = float((~mine & theirs).sum()) / n
                out[f"{root}__both_wrong"] = float((~mine & ~theirs).sum()) / n
                out[f"{root}__disagreement_count"] = float((mine != theirs).sum())
                out[f"{root}__agreement_rate"] = float((mine == theirs).mean()) if len(mine) else math.nan
            stack = np.stack(correct)  # [this model + the others, reference words]
            root, any_word = f"{model}__consensus__{source}__{ear}", stack.shape[1] > 0
            out[f"{root}__mean_correct_models"] = float(stack.sum(0).mean()) if any_word else math.nan
            out[f"{root}__all_correct"] = float(stack.all(0).mean()) if any_word else math.nan
            out[f"{root}__none_correct"] = float((~stack).all(0).mean()) if any_word else math.nan
            out[f"{root}__new_correct_majority_of_others_wrong"] = (
                float((stack[0] & (stack[1:].sum(0) <= 1)).mean()) if any_word else math.nan)
            out[f"{root}__new_wrong_majority_of_others_correct"] = (
                float((~stack[0] & (stack[1:].sum(0) >= 2)).mean()) if any_word else math.nan)
    metrics = ("reference_wer", "reference_cer", "reference_word_match_rate", "reference_hyp_words",
               "reference_insertion", "reference_deletion", "reference_substitution", "token_conf__mean",
               "token_logprob__mean", "entropy_nats__mean", "entropy_normalized__mean")
    for ear in EARS:
        a1, vo = hits["a1", ear], hits["vo", ear]
        root = f"{model}__a1_vs_vo__{ear}"
        agreement = _compare(texts["vo"][ear], texts["a1"][ear])
        out.update({f"{root}__pair_{name}": agreement[name] for name in pair})
        out[f"{root}__recovered_by_vocal"] = float((vo & ~a1).sum()) / n
        out[f"{root}__lost_by_vocal"] = float((~vo & a1).sum()) / n
        out[f"{root}__both_correct"] = float((vo & a1).sum()) / n
        out[f"{root}__both_wrong"] = float((~vo & ~a1).sum()) / n
        out[f"{root}__correctness_delta"] = float(vo.mean() - a1.mean()) if len(a1) else math.nan
        for metric in metrics:
            a, v = basic[f"{model}__a1__{ear}__{metric}"], basic[f"{model}__vo__{ear}__{metric}"]
            out[f"{root}__delta_{metric}__vocal_minus_a1"] = (
                float(v - a) if math.isfinite(a) and math.isfinite(v) else math.nan)
    return out


class SentenceRecognition:
    def __init__(self, work: Work) -> None:
        self.records = {(name, source): transcripts(work, folder, stem)
                        for name, folder in {"mimo": "mimo_asr", "moss_audio": "moss_audio", **OTHERS}.items()
                        for source, stem in SOURCES.items()}

    def features(self, signal: Signal) -> dict[str, float]:
        sid = signal.signal_id
        ears = {key: table[sid]["ears"] for key, table in self.records.items()}
        texts = {key: {ear: str(value[ear]["text"]) for ear in EARS} for key, value in ears.items()}
        out = {}
        for model in ("mimo", "moss_audio"):
            basic = {}
            for source in SOURCES:
                basic.update(_source_features(f"{model}__{source}", ears[model, source], signal.prompt))
            out.update(basic)
            if model == "mimo":  # only the MiMo comparisons are used by the models
                own = {source: texts[model, source] for source in SOURCES}
                others = {(other, source): texts[other, source] for other in OTHERS for source in SOURCES}
                out.update(_cross_features(model, own, others, signal.prompt, basic))
        return out
