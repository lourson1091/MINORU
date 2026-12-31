"""Metadata (4) and per-recording Qwen3-ASR / Parakeet statistics (496).

For Audio1 and the Audio2 vocal stem ("vocal"), each model and ear: agreement of the transcript with the lyrics,
distributions of the token statistics, agreement between the ears and the number of encoder frames.

Reads   WORK/inputs.json, WORK/speech/transcripts/{qwen3_asr,parakeet_tdt}/{audio1,audio2_vocals}.json
Writes  WORK/clip_features/asr_record_scalars.npz
Environment: main.
"""
from __future__ import annotations

import math

import numpy as np

from shared.workdir import SEVERITIES, parse_work
from clip_features.asr_common import EARS, save_rows, transcripts
from clip_features.asr_text import align_fewest_substitutions, jaccard, normalize, stats

MODELS = (("qwen", "qwen3_asr"), ("parakeet", "parakeet_tdt"))
SOURCES = (("audio1", "audio1"), ("vocal", "audio2_vocals"))
SERIES = (("token_conf", "token_confidences"), ("word_conf", "word_confidences"), ("token_logprob", "token_logprobs"),
          ("entropy_nats", "token_entropy_nats"), ("entropy_normalized", "token_entropy_normalized"))


def agreement(reference: str, hypothesis: str) -> dict[str, float]:
    lhs, rhs = normalize(reference, "NFKD"), normalize(hypothesis, "NFKD")
    ref_words, hyp_words = lhs.split(), rhs.split()
    word = align_fewest_substitutions(ref_words, hyp_words)
    char = align_fewest_substitutions(list(lhs), list(rhs))
    return {"wer": word["distance"] / max(len(ref_words), 1),
            "cer": char["distance"] / max(len(lhs), 1),
            "word_match_rate": word["hits"] / max(len(ref_words), 1),
            "hyp_words": float(len(hyp_words)),
            "hyp_chars": float(len(rhs)),
            "insertion": float(word["insertions"]),
            "deletion": float(word["deletions"]),
            "substitution": float(word["substitutions"]),
            "word_edit_distance": float(word["distance"]),
            "char_edit_distance": float(char["distance"]),
            "token_jaccard": jaccard(ref_words, hyp_words),
            "exact": float(lhs == rhs)}


def encoder_frames(model: str, samples: int) -> int:
    """Length of the audio encoder output for a 16 kHz waveform."""
    frames = samples // 160                                     # log-mel frames
    if model == "parakeet":
        for _ in range(3):                                      # three subsampling layers of stride 2
            frames = -(-frames // 2)
        return frames
    last = (frames % 100 - 1) // 2 + 1                          # Qwen3-ASR encodes in chunks of 100 frames -> 13
    return ((last - 1) // 2 + 1 - 1) // 2 + 1 + (frames // 100) * 13


def record_features(model: str, record: dict, prompt: str, prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for ear in EARS:
        item, root = record["ears"][ear], f"{prefix}__{ear}"
        out.update({f"{root}__reference_{k}": v for k, v in agreement(prompt, item["text"]).items()})
        for short, key in SERIES:
            values = item.get(key)
            out[f"{root}__{short}__available"] = float(bool(values))
            out.update({f"{root}__{short}__{k}": v for k, v in stats(values).items()})
        out[f"{root}__recognized_token_count"] = float(len(item.get("token_texts") or []))
        for short, key in SERIES[:2]:
            values = np.asarray(item.get(key) or [], dtype=float)
            out[f"{root}__{short}__low_rate_0p5"] = float(np.mean(values < 0.5)) if len(values) else math.nan
        out[f"{root}__hidden_valid_frames"] = float(encoder_frames(model, record["samples"]))
    left, right = (record["ears"][ear]["text"] for ear in EARS)
    out.update({f"{prefix}__left_right_{k}": v for k, v in agreement(left, right).items()})
    return out


def main() -> None:
    work = parse_work(__doc__).work
    signals = work.signals()
    records = {(m, s): transcripts(work, model, source) for m, model in MODELS for s, source in SOURCES}
    rows = []
    for signal in signals:
        row = {"n_words": float(signal.n_words)}
        for severity in SEVERITIES:
            row["severity_" + severity.lower().replace(" ", "_")] = float(signal.hearing_loss == severity)
        for m, _ in MODELS:
            for s, _ in SOURCES:
                row.update(record_features(m, records[m, s][signal.signal_id], signal.prompt, f"{s}__{m}"))
        rows.append(row)
    save_rows(work, "asr_record_scalars", rows)


if __name__ == "__main__":
    main()
