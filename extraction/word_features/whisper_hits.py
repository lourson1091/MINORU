"""Which words Whisper-large-v3 recognised in Audio1, and its scores for the whole sentence.

Reads WORK/speech/transcripts/whisper_large_v3_batch4/audio1.json.
Two different text normalisations are used: the sentence scores have their own (below), the word hits use the
scorer of the CLIP1 system Stereo Chorus of Whispers on the transcript and compare with the unnormalised lyric words.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from shared.workdir import Signal, Work
from word_features.sources import EARS, csv_round_trip, transcripts, use_clip1_code
from word_features.text import align_words

CONTRACTIONS = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "ain't": "is not", "i'm": "i am",
    "you're": "you are", "we're": "we are", "they're": "they are", "it's": "it is", "that's": "that is",
    "there's": "there is", "i've": "i have", "you've": "you have", "we've": "we have", "they've": "they have",
    "i'll": "i will", "you'll": "you will", "we'll": "we will", "they'll": "they will",
}
SUFFIXES = ((r"n't\b", " not"), (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"), (r"'m\b", " am"))


def _normalize(text: object) -> str:
    value = unicodedata.normalize("NFKC", str(text)).lower().replace("’", "'")
    for short, full in CONTRACTIONS.items():
        value = re.sub(rf"\b{re.escape(short)}\b", full, value)
    for pattern, full in SUFFIXES:
        value = re.sub(pattern, full, value)
    return " ".join(re.findall(r"[a-z0-9]+", value))


def _counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int, int]:
    """(hits, substitutions, deletions, insertions) of the minimal-distance alignment with most hits."""
    previous = [(j, 0, 0, 0, j) for j in range(len(hypothesis) + 1)]  # (cost, -hits, S, D, I)
    for i, left in enumerate(reference, 1):
        current = [(i, 0, 0, i, 0)]
        for j, right in enumerate(hypothesis, 1):
            d, u, c = previous[j - 1], previous[j], current[j - 1]
            if left == right:
                current.append((d[0], d[1] - 1, d[2], d[3], d[4]))
                continue
            current.append(min((d[0] + 1, d[1], d[2] + 1, d[3], d[4]), (u[0] + 1, u[1], u[2], u[3] + 1, u[4]),
                               (c[0] + 1, c[1], c[2], c[3], c[4] + 1)))
        previous = current
    _, hits, substitutions, deletions, insertions = previous[-1]
    return -hits, substitutions, deletions, insertions


def _distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _metrics(reference: object, hypothesis: object, confidences) -> dict[str, float]:
    ref_text, hyp_text = _normalize(reference), _normalize(hypothesis)
    ref, hyp = ref_text.split(), hyp_text.split()
    hits, substitutions, deletions, insertions = _counts(ref, hyp)
    n = max(len(ref), 1)
    precision, recall = hits / max(len(hyp), 1), hits / n
    confidence = np.asarray(list(confidences), dtype=float)
    confidence = confidence[np.isfinite(confidence)]
    if not len(confidence):
        confidence = np.asarray([0.0])
    return {
        "ref_words": float(len(ref)), "hyp_words": float(len(hyp)), "hits": float(hits),
        "substitutions": float(substitutions), "deletions": float(deletions), "insertions": float(insertions),
        "hit_rate": recall, "precision": precision,
        "f1": 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "wer": (substitutions + deletions + insertions) / n,
        "cer": _distance(ref_text, hyp_text) / max(len(ref_text), 1),
        "length_ratio": len(hyp) / n,
        "confidence_mean": float(np.mean(confidence)), "confidence_min": float(np.min(confidence)),
        "confidence_p10": float(np.quantile(confidence, 0.1)),
    }


def _sentence_row(prompt: str, ears: dict) -> dict:
    left, right = (_metrics(prompt, ears[ear]["text"], ears[ear]["token_confidences"]) for ear in EARS)
    row = {f"hypothesis_{ear}": ears[ear]["text"] for ear in EARS}
    for ear, metrics in zip(EARS, (left, right)):
        row.update({f"asr_{ear}_{name}": value for name, value in metrics.items()})
    for name, key in (("hit_rate", "hit_rate"), ("wer", "wer"), ("confidence", "confidence_mean")):
        row[f"asr_{name}_max"] = max(left[key], right[key])
        row[f"asr_{name}_min"] = min(left[key], right[key])
        row[f"asr_{name}_absdiff"] = abs(left[key] - right[key])
    row["asr_lr_agreement_wer"] = _metrics(ears["left"]["text"], ears["right"]["text"], [])["wer"]
    return row


class WhisperHits:
    def __init__(self, work: Work, signals: list[Signal]) -> None:
        repo = use_clip1_code(work)
        from transcription_scorer import SentenceScorer

        self.scorer = SentenceScorer(repo / "contractions.csv")
        records = transcripts(work, "whisper_large_v3_batch4", "audio1")
        table = csv_round_trip(pd.DataFrame(
            [_sentence_row(s.prompt, records[s.signal_id]["ears"]) for s in signals]))
        self.table = {s.signal_id: row for s, row in zip(signals, table.to_dict("records"), strict=True)}

    def _words(self, text: object) -> list[str]:
        if not isinstance(text, str) or not text.strip():
            return []
        return str(self.scorer.get_word_sequence(text)).lower().split()

    def rows(self, signal: Signal) -> list[dict]:
        sentence = self.table[signal.signal_id]
        common = {f"whisper_sample_{name}": value for name, value in sentence.items() if name.startswith("asr_")}
        rows = [dict(common) for _ in signal.words]
        for ear in EARS:
            hypothesis = self._words(sentence[f"hypothesis_{ear}"])
            alignment = align_words(signal.words, hypothesis)
            denominator = max(len(hypothesis) - 1, 1)
            for row, word, status, index, ambiguous in zip(rows, signal.words, alignment.status, alignment.matched,
                                                           alignment.ambiguous, strict=True):
                matched = hypothesis[index] if index is not None else ""
                prefix = f"whisper_{ear}_word"
                row[f"{prefix}_hit"] = float(status == "hit")
                row[f"{prefix}_substitution"] = float(status == "substitution")
                row[f"{prefix}_deletion"] = float(status == "deletion")
                row[f"{prefix}_ambiguous"] = float(ambiguous)
                row[f"{prefix}_hypothesis_position"] = index / denominator if index is not None else -1.0
                row[f"{prefix}_matched_char_similarity"] = float(
                    SequenceMatcher(None, word, matched).ratio() if matched else 0.0)
        for row in rows:
            left, right = row["whisper_left_word_hit"], row["whisper_right_word_hit"]
            row["whisper_word_both_hit"] = left * right
            row["whisper_word_either_hit"] = float(max(left, right))
            row["whisper_word_lr_hit_disagreement"] = abs(left - right)
            row["whisper_word_lr_similarity_absdiff"] = abs(
                row["whisper_left_word_matched_char_similarity"] - row["whisper_right_word_matched_char_similarity"])
        return rows
