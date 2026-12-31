"""The word-level arrays of the feature bundle (env: main, CPU).

Run after separation, the speech steps, ``clip1_word_probs`` and ``clip1_quality``.
Reads  the outputs of those steps, the recordings and resources/word_feature_columns.json (order of the columns).
Writes WORK/word_features/word/ (signals in the order of inputs.json, max words = longest prompt):
  local.npy      float32 (signals, max words, 1090)  per-word features, NaN = missing and padding
  ctx.npy        float32 (signals, 815)              sentence features, NaN = missing
  word_hash.npy  int64   (signals, max words)        hash bucket of each lyric word, 0 = padding
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from shared.workdir import RESOURCES, Work, parse_work, save_array
from word_features.acoustics import acoustic_rows
from word_features.clip1 import clip1_table
from word_features.intervals import alignment_table
from word_features.lyrics import Lexicon
from word_features.masking import masking_rows
from word_features.sentence_asr import SentenceRecognition
from word_features.sources import csv_round_trip, read_json
from word_features.whisper_hits import WhisperHits
from word_features.word_asr import WordRecognition


def word_table(work: Work) -> pd.DataFrame:
    """One row per lyric word (signal and word order) with every per-word column."""
    signals = work.signals()
    lexicon, hits, recognition = Lexicon(work), WhisperHits(work, signals), WordRecognition(work)
    aligned = read_json(work.root / "speech" / "alignment" / "audio1_vocals.json")
    rows, masking, acoustics = [], [], []
    for count, signal in enumerate(signals, 1):
        words = lexicon.rows(signal)
        for index, (row, extra) in enumerate(zip(words, hits.rows(signal), strict=True)):
            row.update(extra, signal=count - 1, word_index=index)
        recognition.add(signal, words)
        rows.extend(words)
        intervals = aligned[signal.signal_id]["words"]
        teacher = recognition.teacher[signal.signal_id]["teacher_forced"]["words"]
        masking.extend(masking_rows(work, signal, intervals, teacher))
        acoustics.extend(acoustic_rows(work, signal, intervals))
        if count % 100 == 0:
            print(f"word features: {count}/{len(signals)}", flush=True)
    return pd.concat([pd.DataFrame(rows), clip1_table(work, signals), alignment_table(work, signals),
                      csv_round_trip(pd.DataFrame(masking), "%.12g"), csv_round_trip(pd.DataFrame(acoustics))], axis=1)


def main() -> None:
    work: Work = parse_work(__doc__).work
    out = work.dir("word_features", "word")
    if (out / "word_hash.npy").is_file():
        return
    columns = json.loads((RESOURCES / "word_feature_columns.json").read_text(encoding="utf-8"))
    signals = work.signals()
    frame = word_table(work)

    sentence = SentenceRecognition(work)
    asr = pd.DataFrame([sentence.features(signal) for signal in signals])
    word_context = [name for name in columns["context"] if name in frame]
    asr_context = [name for name in columns["context"] if name not in frame]
    # a sentence feature is the value repeated on every word row
    first = frame.groupby("signal", sort=True)[word_context].first()
    context = np.concatenate([first.replace([np.inf, -np.inf], np.nan).to_numpy(np.float32),
                              asr[asr_context].to_numpy(np.float32)], axis=1)
    if word_context + asr_context != columns["context"]:
        raise ValueError("unexpected order of the context columns")

    shape = (len(signals), max(signal.n_words for signal in signals))
    at = (frame["signal"].to_numpy(), frame["word_index"].to_numpy())
    local = np.full((*shape, len(columns["local"])), np.nan, dtype=np.float32)
    local[at] = frame[columns["local"]].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    word_hash = np.zeros(shape, dtype=np.int64)
    word_hash[at] = frame["word_hash"].to_numpy(np.int64)

    save_array(out / "local.npy", local)
    save_array(out / "ctx.npy", context)
    save_array(out / "word_hash.npy", word_hash)  # written last: marks the step as done


if __name__ == "__main__":
    main()
