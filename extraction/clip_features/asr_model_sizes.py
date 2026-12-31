"""Lyrics scores of five Whisper sizes on Audio1 and the Audio2 vocal stem ("vocal"), per ear (216).

Reads   WORK/inputs.json, WORK/speech/transcripts/whisper_{tiny,base,small,medium,large_v3}/{audio1,audio2_vocals}.json
Writes  WORK/clip_features/asr_model_sizes.npz
Environment: main.
"""
from __future__ import annotations

from shared.workdir import parse_work
from clip_features.asr_common import EARS, save_rows, transcripts
from clip_features.asr_text import align_most_hits, edit_distance, normalize, normalize_expanded

SIZES = ("tiny", "base", "small", "medium", "large_v3")
SOURCES = (("audio1", "audio1"), ("vocal", "audio2_vocals"))


def lyrics_scores(reference: str, hypothesis: str) -> dict[str, float]:
    lhs, rhs = normalize_expanded(reference), normalize_expanded(hypothesis)
    ref_words, hyp_words = lhs.split(), rhs.split()
    word = align_most_hits(ref_words, hyp_words)
    chars = edit_distance(lhs, rhs)
    return {"wer": word["distance"] / max(len(ref_words), 1),
            "cer": chars / max(len(lhs), 1),
            "word_match_rate": word["hits"] / max(len(ref_words), 1),
            "word_edit_distance": float(word["distance"]),
            "char_edit_distance": float(chars),
            "insertion": float(word["insertions"]),
            "deletion": float(word["deletions"]),
            "substitution": float(word["substitutions"]),
            "exact": float(normalize(reference) == normalize(hypothesis)),         # without expanding contractions
            "hyp_words": float(len(hyp_words)),
            "hyp_chars": float(len(normalize(hypothesis)))}


def main() -> None:
    work = parse_work(__doc__).work
    signals = work.signals()
    records = {(size, name): transcripts(work, f"whisper_{size}", source) for size in SIZES for name, source in SOURCES}
    rows = []
    for signal in signals:
        row: dict[str, float] = {}
        for size in SIZES:
            for name, _ in SOURCES:
                for ear in EARS:
                    values = lyrics_scores(signal.prompt, records[size, name][signal.signal_id]["ears"][ear]["text"])
                    if size == "large_v3" and name == "audio1":
                        del values["exact"], values["hyp_chars"]       # identical to conf__ features of asr_text_agreement
                    row.update({f"asr__whisper_{size}__{name}__{ear}__{k}": v for k, v in values.items()})
        rows.append(row)
    save_rows(work, "asr_model_sizes", rows)


if __name__ == "__main__":
    main()
