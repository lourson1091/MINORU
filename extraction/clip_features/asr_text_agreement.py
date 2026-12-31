"""Text-only features of the transcripts (232).

dual__*      (116) Whisper-large-v3 and Qwen3-ASR transcripts of Audio1 scored against the lyrics, their agreement and difference
conf__*       (68) confidence statistics of Whisper-large-v3 on Audio1
raw_dual__*   (24) Qwen3-ASR against Parakeet on Audio1
a2sep_dual__* (24) the same on the Audio2 vocal stem

Reads   WORK/inputs.json and WORK/speech/transcripts/<model>/<source>.json of
        whisper_large_v3_batch4_unsuppressed, qwen3_asr_public, whisper_large_v3, parakeet_tdt (audio1) and
        qwen3_asr, parakeet_tdt (audio2_vocals)
Writes  WORK/clip_features/asr_text_agreement.npz
Environment: main.
"""
from __future__ import annotations

import math

import numpy as np

from shared.workdir import Signal, parse_work
from clip_features.asr_common import EARS, save_rows, table, transcripts
from clip_features.asr_record_scalars import agreement as recording_agreement
from clip_features.asr_text import (align_most_hits, edit_distance, jaccard, normalize, normalize_expanded, stats)

METRICS = ("ref_words", "hyp_words", "hits", "substitutions", "deletions", "insertions",
           "hit_rate", "precision", "f1", "wer", "cer", "length_ratio")
PAIR = ("asr_hit_rate_max", "asr_hit_rate_min", "asr_hit_rate_absdiff",
        "asr_wer_min", "asr_wer_max", "asr_wer_absdiff", "asr_lr_agreement_wer")
METRIC_COLUMNS = [f"asr_{ear}_{metric}" for ear in EARS for metric in METRICS] + list(PAIR)
COMPARED = [f"asr_{ear}_{metric}" for ear in EARS for metric in METRICS[6:]] + list(PAIR)      # rates only
THRESHOLDS = (0.2, 0.5, 0.8)


# ----------------------------------------------------------------------------- dual__: two recognisers on Audio1
def scores(reference: str, hypothesis: str) -> dict[str, float]:
    ref, hyp = normalize_expanded(reference), normalize_expanded(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    counts = align_most_hits(ref_words, hyp_words)
    n = max(len(ref_words), 1)
    precision, recall = counts["hits"] / max(len(hyp_words), 1), counts["hits"] / n
    return {"ref_words": float(len(ref_words)), "hyp_words": float(len(hyp_words)),
            **{k: float(counts[k]) for k in ("hits", "substitutions", "deletions", "insertions")},
            "hit_rate": recall, "precision": precision,
            "f1": 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "wer": (counts["substitutions"] + counts["deletions"] + counts["insertions"]) / n,
            "cer": edit_distance(ref, hyp) / max(len(ref), 1),
            "length_ratio": len(hyp_words) / n}


def recogniser_table(signals: list[Signal], records: dict):
    """Transcripts and scores of one recogniser; the transcripts are compared after the CSV round trip."""
    rows = []
    for signal in signals:
        ears = records[signal.signal_id]["ears"]
        row = {f"hypothesis_{ear}": ears[ear]["text"] for ear in EARS}
        left, right = (scores(signal.prompt, ears[ear]["text"]) for ear in EARS)
        for ear, values in zip(EARS, (left, right)):
            row.update({f"asr_{ear}_{k}": values[k] for k in METRICS})
        for key in ("hit_rate", "wer"):
            a, b = left[key], right[key]
            row.update({f"asr_{key}_max": max(a, b), f"asr_{key}_min": min(a, b), f"asr_{key}_absdiff": abs(a - b)})
        row["asr_lr_agreement_wer"] = scores(ears["left"]["text"], ears["right"]["text"])["wer"]
        rows.append(row)
    return table(rows)


def cell(value) -> str:
    """A transcript read back from CSV; empty ones come back as NaN."""
    return "" if isinstance(value, float) and math.isnan(value) else normalize(value)


def word_error(a: str, b: str) -> float:
    a, b = a.split(), b.split()
    return edit_distance(a, b) / max(len(a), len(b), 1)


def dual_features(whisper: dict, qwen: dict) -> dict[str, float]:
    out = {f"dual__{name}__{c}": row[c] for name, row in (("whisper", whisper), ("qwen", qwen)) for c in METRIC_COLUMNS}
    w = {ear: cell(whisper[f"hypothesis_{ear}"]) for ear in EARS}
    q = {ear: cell(qwen[f"hypothesis_{ear}"]) for ear in EARS}
    same = {}
    for ear in EARS:
        a, b = w[ear], q[ear]
        root = f"dual__agreement_{ear}"
        same[ear] = word_error(a, b)
        out[f"{root}_exact"] = float(a == b)
        out[f"{root}_word_error_rate"] = same[ear]
        out[f"{root}_char_error_rate"] = edit_distance(a, b) / max(len(a), len(b), 1)
        out[f"{root}_token_jaccard"] = len(set(a.split()) & set(b.split())) / max(len(set(a.split()) | set(b.split())), 1)
        out[f"{root}_word_count_absdiff"] = float(abs(len(a.split()) - len(b.split())))
    out["dual__agreement_word_error_rate_min_same_ear"] = min(same.values())
    out["dual__agreement_word_error_rate_max_same_ear"] = max(same.values())
    out["dual__agreement_word_error_rate_absdiff_same_ear"] = abs(same["left"] - same["right"])
    out["dual__agreement_word_error_rate_cross_left_right"] = word_error(w["left"], q["right"])
    out["dual__agreement_word_error_rate_cross_right_left"] = word_error(w["right"], q["left"])
    out["dual__agreement_exact_any_same_ear"] = max(out["dual__agreement_left_exact"], out["dual__agreement_right_exact"])
    for c in COMPARED:
        delta = qwen[c] - whisper[c]
        out[f"dual__model_delta__{c}"] = delta
        out[f"dual__model_absdiff__{c}"] = abs(delta)
    return out


# ----------------------------------------------------------------------------- conf__: Whisper-large-v3 confidence
def confidence_features(record: dict, prompt: str) -> dict[str, float]:
    out: dict[str, float] = {}
    prefix = "conf__whisper_large_v3"

    def compare(left: str, right: str) -> dict[str, float]:
        a, b = normalize(left), normalize(right)
        return {"char_error_rate": edit_distance(a, b) / max(len(a), 1),
                "token_jaccard": jaccard(a.split(), b.split()),
                "exact": float(a == b),
                "word_count_absdiff": float(abs(len(a.split()) - len(b.split())))}

    for ear in EARS:
        item, root = record["ears"][ear], f"{prefix}__{ear}"
        out[f"{root}__hyp_chars"] = float(len(normalize(item["text"])))
        for short, key in (("token_conf", "token_confidences"), ("word_conf", "word_confidences")):
            values = item.get(key)
            out[f"{root}__{short}__available"] = float(bool(values))
            out.update({f"{root}__{short}__{k}": v for k, v in stats(values).items()})
            for t in THRESHOLDS:
                out[f"{root}__{short}__low_le_{t:g}"] = (float(np.mean(np.asarray(values, dtype=float) <= t))
                                                         if values else math.nan)
        logprobs = stats(item.get("token_logprobs"), quantiles=(("p10", 0.10),))
        out.update({f"{root}__token_logprob__{k}": v for k, v in logprobs.items()})
        against = compare(prompt, item["text"])
        out.update({f"{root}__reference_{k}": against[k] for k in ("token_jaccard", "exact", "word_count_absdiff")})
    between = compare(record["ears"]["left"]["text"], record["ears"]["right"]["text"])
    out.update({f"{prefix}__left_right_{k}": v for k, v in between.items()})
    return out


def main() -> None:
    work = parse_work(__doc__).work
    signals = work.signals()
    whisper = recogniser_table(signals, transcripts(work, "whisper_large_v3_batch4_unsuppressed", "audio1"))
    qwen = recogniser_table(signals, transcripts(work, "qwen3_asr_public", "audio1"))
    confidence = transcripts(work, "whisper_large_v3", "audio1")
    pairs = {prefix: (transcripts(work, "qwen3_asr_public" if source == "audio1" else "qwen3_asr", source),
                      transcripts(work, "parakeet_tdt", source))
             for prefix, source in (("raw_dual", "audio1"), ("a2sep_dual", "audio2_vocals"))}
    rows = []
    for i, signal in enumerate(signals):
        sid = signal.signal_id
        row = dual_features(whisper.iloc[i].to_dict(), qwen.iloc[i].to_dict())
        row.update(confidence_features(confidence[sid], signal.prompt))
        for prefix, (first, second) in pairs.items():
            for ear in EARS:
                values = recording_agreement(first[sid]["ears"][ear]["text"], second[sid]["ears"][ear]["text"])
                row.update({f"{prefix}__{ear}__qwen_parakeet_{k}": v for k, v in values.items()})
        rows.append(row)
    save_rows(work, "asr_text_agreement", rows)


if __name__ == "__main__":
    main()
