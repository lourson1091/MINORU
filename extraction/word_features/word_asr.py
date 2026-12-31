"""Per-word features from the speech recognisers.

Teacher-forced Whisper scores of the lyrics (audio1), and what Qwen3-ASR and Parakeet recognised in audio1, audio2
and their vocal stems, with the agreement between recognisers and the differences between recordings.

Reads WORK/speech/teacher_forced/whisper_large_v3.json and WORK/speech/transcripts/{qwen3_asr,parakeet_tdt}/.
In column names vocal1 / vocal2 are the vocal stems of audio1 / audio2.
"""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from shared.workdir import Signal, Work
from word_features.sources import EARS, read_json, transcripts
from word_features.text import align_words

SOURCES = {"audio1": "audio1", "vocal1": "audio1_vocals", "audio2": "audio2", "vocal2": "audio2_vocals"}
MODELS = {"qwen": "qwen3_asr", "parakeet": "parakeet_tdt"}
TOKEN_METRICS = ("word_confidence", "token_confidence_mean", "token_confidence_min", "token_logprob_mean",
                 "token_logprob_min", "token_entropy_mean", "token_entropy_max")
DELTAS = (("audio2", "audio1"), ("vocal1", "audio1"), ("vocal2", "audio2"), ("vocal2", "vocal1"))


def _hypothesis_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", str(text).lower().replace("’", "'"))


def _token_statistics(ear: dict) -> list[dict[str, float]]:
    """Token statistics grouped into words by the word-start markers of the tokenizer."""
    logs = ear.get("token_logprobs") or []
    confidences = ear.get("token_confidences") or []
    entropies = ear.get("token_entropy_nats") or []
    groups: list[list[int]] = []
    for index, piece in enumerate(str(p) for p in ear.get("token_texts") or []):
        if not re.search(r"[A-Za-z0-9]", piece.replace("Ġ", " ").replace("▁", " ")):
            continue
        if index == 0 or piece.startswith(("Ġ", "▁")) or not groups:
            groups.append([])
        groups[-1].append(index)
    word_confidences = ear.get("word_confidences") or []
    out = []
    for position, indices in enumerate(groups):
        log, conf, entropy = (np.asarray([values[i] for i in indices if i < len(values)], dtype=float)
                              for values in (logs, confidences, entropies))
        out.append({
            "word_confidence": float(word_confidences[position]) if position < len(word_confidences) else math.nan,
            "token_confidence_mean": float(np.mean(conf)) if conf.size else math.nan,
            "token_confidence_min": float(np.min(conf)) if conf.size else math.nan,
            "token_logprob_mean": float(np.mean(log)) if log.size else math.nan,
            "token_logprob_min": float(np.min(log)) if log.size else math.nan,
            "token_entropy_mean": float(np.mean(entropy)) if entropy.size else math.nan,
            "token_entropy_max": float(np.max(entropy)) if entropy.size else math.nan,
        })
    return out


def _recognition(rows: list[dict], reference: list[str], ear: dict, prefix: str) -> None:
    hypothesis = _hypothesis_words(ear.get("text", ""))
    alignment = align_words([word.lower() for word in reference], hypothesis)
    statistics = _token_statistics(ear)
    denominator = max(len(hypothesis) - 1, 1)
    for row, word, status, index, ambiguous in zip(rows, reference, alignment.status, alignment.matched,
                                                   alignment.ambiguous, strict=True):
        matched = hypothesis[index] if index is not None else ""
        row[f"{prefix}_available"] = 1.0
        row[f"{prefix}_hit"] = float(status == "hit")
        row[f"{prefix}_substitution"] = float(status == "substitution")
        row[f"{prefix}_deletion"] = float(status == "deletion")
        row[f"{prefix}_insertion_count"] = float(alignment.insertions)
        row[f"{prefix}_insertion_rate"] = float(alignment.insertions / max(len(reference), 1))
        row[f"{prefix}_ambiguous"] = float(ambiguous)
        row[f"{prefix}_hypothesis_position"] = float(index / denominator) if index is not None else -1.0
        row[f"{prefix}_char_similarity"] = (
            float(SequenceMatcher(None, word.lower(), matched).ratio()) if matched else 0.0)
        # the word groups of the tokens are looked up by the position of the matched word
        group = statistics[index] if index is not None and index < len(statistics) else {}
        for metric in TOKEN_METRICS:
            row[f"{prefix}_{metric}"] = float(group.get(metric, math.nan))
    confidence = np.asarray([row[f"{prefix}_word_confidence"] for row in rows], dtype=float)
    finite = np.isfinite(confidence)
    mean = float(np.mean(confidence[finite])) if finite.any() else math.nan
    std = float(np.std(confidence[finite])) if finite.any() else math.nan
    ranks = pd.Series(confidence).rank(method="average", pct=True).to_numpy(float)
    for row, value, rank in zip(rows, confidence, ranks, strict=True):
        row[f"{prefix}_word_confidence_z"] = (
            float((value - mean) / std) if np.isfinite(value) and std > 1e-8 else
            (0.0 if np.isfinite(value) else math.nan))
        row[f"{prefix}_word_confidence_rank"] = float(rank) if np.isfinite(rank) else math.nan


def _agreement(row: dict) -> None:
    """Qwen against Parakeet (and, on audio1, against Whisper) and differences between recordings."""
    for source in SOURCES:
        for ear in EARS:
            prefixes = [f"gen_{model}_{source}_{ear}" for model in MODELS]
            hits = [row[f"{p}_hit"] for p in prefixes]
            z = [row[f"{p}_word_confidence_z"] for p in prefixes]
            finite = np.asarray([v for v in z if np.isfinite(v)], dtype=float)
            root = f"agreement_{source}_{ear}"
            row[f"{root}_models_available"] = float(len(prefixes))
            row[f"{root}_correct_model_count"] = float(sum(hits))
            row[f"{root}_recognition_agreement"] = float(1.0 - abs(hits[0] - hits[1]))
            for name, function in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
                row[f"{root}_confidence_{name}"] = float(function(finite)) if finite.size else math.nan
            row[f"{root}_qwen_minus_parakeet_confidence"] = float(z[0] - z[1]) if all(np.isfinite(z)) else math.nan
            row[f"{root}_confidence_disagreement"] = float(abs(z[0] - z[1])) if all(np.isfinite(z)) else math.nan
            q, p = (row[f"{prefix}_token_entropy_mean"] for prefix in prefixes)
            row[f"{root}_entropy_disagreement"] = float(abs(q - p)) if np.isfinite(q) and np.isfinite(p) else math.nan
    for model in MODELS:
        for ear in EARS:
            for left, right in DELTAS:
                for metric in ("word_confidence", "token_logprob_mean", "token_entropy_mean", "hit"):
                    a, b = (row[f"gen_{model}_{source}_{ear}_{metric}"] for source in (left, right))
                    row[f"delta_{model}_{ear}_{left}_minus_{right}_{metric}"] = (
                        float(a - b) if np.isfinite(a) and np.isfinite(b) else math.nan)
    for ear in EARS:
        whisper = row[f"whisper_{ear}_word_hit"]
        qwen, parakeet = (row[f"gen_{model}_audio1_{ear}_hit"] for model in MODELS)
        root = f"agreement_audio1_{ear}"
        hits = np.asarray([whisper, qwen, parakeet], dtype=float)
        row[f"{root}_whisper_qwen_hit_disagreement"] = abs(whisper - qwen)
        row[f"{root}_whisper_parakeet_hit_disagreement"] = abs(whisper - parakeet)
        row[f"{root}_whisper_minus_qwen_hit"] = whisper - qwen
        row[f"{root}_whisper_minus_parakeet_hit"] = whisper - parakeet
        row[f"{root}_three_model_correct_count"] = float(hits.sum())
        row[f"{root}_three_model_available"] = 3.0
        row[f"{root}_three_model_hit_mean"] = float(hits.sum()) / 3.0
        row[f"{root}_three_model_hit_std"] = float(hits.std())
        row[f"{root}_three_model_unanimous"] = float(hits.max() == hits.min())


class WordRecognition:
    def __init__(self, work: Work) -> None:
        self.teacher = read_json(work.root / "speech" / "teacher_forced" / "whisper_large_v3.json")
        self.records = {(model, source): transcripts(work, name, folder)
                        for model, name in MODELS.items() for source, folder in SOURCES.items()}

    def add(self, signal: Signal, rows: list[dict]) -> None:
        """Add the columns to ``rows`` (one dict per word, already holding the ``whisper_*_word_hit`` columns)."""
        words = self.teacher[signal.signal_id]["teacher_forced"]["words"]
        for row, word in zip(rows, words, strict=True):
            row["tf_whisper_audio1_available"] = 1.0
            for key, value in word.items():
                if key not in ("word_index", "word", "better_ear") and isinstance(value, (int, float)):
                    row[f"tf_whisper_audio1_{key}"] = float(value)
        for source in SOURCES:
            for model in MODELS:
                ears = self.records[model, source][signal.signal_id]["ears"]
                for ear in EARS:
                    _recognition(rows, signal.words, ears[ear], f"gen_{model}_{source}_{ear}")
        for row in rows:
            _agreement(row)
