"""Features of the HeartTranscriptor outputs: scores of the lyrics (54) and of the free transcription (94).

ht_tf__*          teacher-forced lyrics; v = Audio2 vocal stem, a1 = Audio1; sentence values, then word values summarised
ht_dec_vocal__*   transcript of the Audio2 vocal stem against the lyrics and against the Whisper-large-v3 transcript

Reads   WORK/clip_features/heart_transcriptor/{lyrics,transcripts}.json
        WORK/speech/transcripts/whisper_large_v3/audio2_vocals.json
Writes  WORK/clip_features/heart_lyrics.npz, heart_transcript.npz
Environment: main.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata

import numpy as np
import pandas as pd

from shared.workdir import Work, parse_work
from clip_features.asr_common import EARS, save_group, transcripts

SOURCES = (("v", "vocal"), ("a1", "audio1"))
WORD_KEYS = ("mean_lp", "min_lp", "nnll", "mean_ent", "conf")
LOW_LOGPROB = -1.0


# ------------------------------------------------------------------ lyrics
def word_tokens(text: str, offsets: list[list[int]]) -> list[list[int]]:
    """Token indices of every word; empty for a word touched by a token that is not inside exactly one word."""
    spans, position = [], 0
    for index, word in enumerate(text.split()):
        at = text.index(word, position)
        position = at + len(word)
        spans.append((at if index == 0 else at - 1, position))          # a word owns the space before it
    tokens: list[list[int]] = [[] for _ in spans]
    ambiguous = set()
    for token, (first, last) in enumerate(offsets):
        inside = [j for j, (a, b) in enumerate(spans) if a <= first and last <= b] if last > first else []
        if len(inside) == 1:
            tokens[inside[0]].append(token)
        else:
            ambiguous.update(j for j, (a, b) in enumerate(spans) if first < b and last > a)
    return [[] if j in ambiguous else found for j, found in enumerate(tokens)]


def word_values(tokens: list[int], logprob: np.ndarray, entropy: np.ndarray) -> dict[str, np.ndarray]:
    """(left, right) values of one word."""
    pairs = [(logprob[tokens, ear], entropy[tokens, ear]) for ear in range(2)]
    mean = np.array([lp.mean() for lp, _ in pairs])
    return {"mean_lp": mean, "min_lp": np.array([lp.min() for lp, _ in pairs]),
            "nnll": np.array([-lp.sum() / len(tokens) for lp, _ in pairs]),
            "mean_ent": np.array([ent.mean() for _, ent in pairs]), "conf": np.exp(mean)}


def lyrics_table(work: Work, records: dict) -> tuple[list[str], np.ndarray]:
    word_names = ([f"tr_{s}_{key}" for s, _ in SOURCES for key in WORD_KEYS]
                  + [f"tr_{s}_mean_lp_lr_absdiff" for s, _ in SOURCES])
    sentences, words, owner = [], [], []
    for row, signal in enumerate(work.signals()):
        record = records[signal.signal_id]
        tokens = word_tokens(record["text"], record["offsets"])
        count = len(record["offsets"])
        sentence: dict[str, float] = {}
        table = [dict.fromkeys(word_names, math.nan) for _ in tokens]
        for short, source in SOURCES:
            logprob, entropy = np.array(record[source]["lp"]), np.array(record[source]["ent"])
            text_lp, text_ent = logprob[:count], entropy[:count]        # the last row is the end-of-text token
            mean = text_lp.mean(0).mean()
            sentence.update({
                f"trg_{short}_mean_lp": mean, f"trg_{short}_nnll": -mean, f"trg_{short}_min_lp": text_lp.min(0).mean(),
                f"trg_{short}_eot_lp": logprob[count].mean(), f"trg_{short}_mean_ent": text_ent.mean(),
                f"trg_{short}_conf": np.exp(mean), f"trg_{short}_n_tok": count,
                f"trg_{short}_word_coverage": np.mean([bool(found) for found in tokens])})
            for values, found in zip(table, tokens):
                if found:
                    word = word_values(found, text_lp, text_ent)
                    values.update({f"tr_{short}_{key}": word[key].mean() for key in WORD_KEYS})
                    values[f"tr_{short}_mean_lp_lr_absdiff"] = abs(word["mean_lp"][0] - word["mean_lp"][1])
        sentences.append(sentence)
        words += table
        owner += [row] * len(table)

    sentence_frame = pd.DataFrame(sentences)
    frame = pd.DataFrame(np.array([[w[name] for name in word_names] for w in words], dtype=np.float32), columns=word_names)
    owner = np.array(owner)
    summary = frame.groupby(owner)[word_names].agg(["mean", "min", "std"])
    summary.columns = [f"{name}__{statistic}" for name, statistic in summary.columns]
    low = (frame[[n for n in word_names if n.endswith("mean_lp")]] < LOW_LOGPROB).groupby(owner).mean()
    low.columns = [f"{name}__frac_lt_m1" for name in low.columns]
    names = [f"ht_tf__{n}" for n in (*sentence_frame.columns, *summary.columns, *low.columns)]
    return names, np.concatenate([part.to_numpy(np.float32) for part in (sentence_frame, summary, low)], axis=1)


# ------------------------------------------------------------------ transcript
def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("’", "'").replace("-", " ")
    return [word.strip("'") for word in re.sub(r"[^a-z0-9' ]+", " ", text).split() if word.strip("'")]


def plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold().replace("’", "'")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def edit_table(reference, hypothesis) -> list[list[int]]:
    table = [list(range(len(hypothesis) + 1))]
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(table[-1][j - 1] + (a != b), table[-1][j] + 1, row[-1] + 1))
        table.append(row)
    return table


def align(reference: list[str], hypothesis: list[str]) -> str:
    """One optimal alignment as a string of H(it), S, D, I; ties: diagonal, then deletion, then insertion."""
    table = edit_table(reference, hypothesis)
    i, j, path = len(reference), len(hypothesis), []
    while i > 0 or j > 0:
        same = i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1]
        if i > 0 and j > 0 and table[i][j] == table[i - 1][j - 1] + (not same):
            path.append("H" if same else "S")
            i, j = i - 1, j - 1
        elif i > 0 and table[i][j] == table[i - 1][j] + 1:
            path.append("D")
            i -= 1
        else:
            path.append("I")
            j -= 1
    return "".join(reversed(path))


def errors(path: str) -> int:
    return len(path) - path.count("H")


def ear_features(prompt: str, ear: dict, other_text: str) -> dict[str, float]:
    lyrics, heard, other = normalize(prompt), normalize(ear["text"]), normalize(plain(other_text))
    path, other_path = align(lyrics, heard), align(lyrics, other)
    n = max(len(lyrics), 1)
    chars, heard_chars = " ".join(lyrics), " ".join(heard)
    hit = np.array([step == "H" for step in path if step != "I"], dtype=bool)
    other_hit = np.array([step == "H" for step in other_path if step != "I"], dtype=bool)
    return {
        "wer": errors(path) / n, "cer": edit_table(chars, heard_chars)[-1][-1] / max(len(chars), 1),
        "hit": path.count("H") / n, "sub": path.count("S") / n, "del": path.count("D") / n, "ins": path.count("I") / n,
        "max_run": max(map(len, re.findall("H+", path)), default=0) / n, "len_ratio": len(heard) / n,
        "exact": float(errors(path) == 0), "empty": float(not heard),
        "jaccard": len(set(lyrics) & set(heard)) / max(len(set(lyrics) | set(heard)), 1),
        "rep": 1 - len(set(heard)) / len(heard) if heard else 0.0,
        "vs_other_wer": errors(align(other, heard)) / max(len(other), 1),
        "only_ht": float((hit & ~other_hit).sum()) / n, "only_other": float((~hit & other_hit).sum()) / n,
        "both_hit": float((hit & other_hit).sum()) / n, "neither": float((~hit & ~other_hit).sum()) / n,
        **{f"self_{key}": math.nan if ear[key] is None else ear[key] for key in ("mean_lp", "min_lp", "mean_ent", "eot_lp")},
        "n_tok": float(ear["n_tokens"]), "hit_max": float(ear["hit_max"]),
    }


def transcript_row(prompt: str, ears: list[dict], whisper: dict) -> dict[str, float]:
    left, right = (ear_features(prompt, ear, whisper[side]["text"]) for ear, side in zip(ears, EARS))
    row = {}
    for key in left:
        pair = np.array([left[key], right[key]], dtype=float)
        row.update({f"mean__{key}": pair.mean(), f"min__{key}": pair.min(), f"max__{key}": pair.max(),
                    f"absdiff__{key}": abs(pair[0] - pair[1])})
    first, second = (normalize(ear["text"]) for ear in ears)
    row["lr_disagree_wer"] = errors(align(first, second)) / max(len(first), 1)
    row["lr_exact"] = float(first == second)
    return row


def main() -> None:
    work = parse_work(__doc__).work
    outputs = work.root / "clip_features" / "heart_transcriptor"
    lyrics, heard = (json.loads((outputs / f"{name}.json").read_text(encoding="utf-8")) for name in ("lyrics", "transcripts"))
    save_group(work, "heart_lyrics", *lyrics_table(work, lyrics))
    whisper = transcripts(work, "whisper_large_v3", "audio2_vocals")
    frame = pd.DataFrame([transcript_row(s.prompt, heard[s.signal_id], whisper[s.signal_id]["ears"]) for s in work.signals()])
    save_group(work, "heart_transcript", [f"ht_dec_vocal__{name}" for name in frame.columns], frame.to_numpy(np.float32))


if __name__ == "__main__":
    main()
