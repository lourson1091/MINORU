"""Shared by the word-embedding modules: word intervals, encoder-frame windows, mean pooling and the output arrays.

Reads  WORK/speech/words_vocal2.csv.gz   word intervals on the Audio2 vocal stem (signal_id, word_index, start, end, failed)
Writes WORK/word_embeddings/word/emb_<name>.npy    float16 (signals, max words, 2 ears, D); NaN for padding and for words without frames
       WORK/word_embeddings/word/flags_<name>.npy  float32 (signals, max words, 2): [word was pooled (0/1), pooled frames / 10]; 0 for padding
Signals are in the order of inputs.json, the second axis is the word index, max words = longest prompt of inputs.json.
"""
from __future__ import annotations

import csv
import gzip
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soxr

from shared.audio import read_stereo
from shared.workdir import Work, pretrained, save_array

PAD_SECONDS = 0.04                                          # added on both sides of a word interval

Span = Callable[[float, float, int], tuple[int, int]]       # (start s, end s, frames) -> (first frame, one past the last)


def load_ears(path: Path, rate: int) -> list[np.ndarray]:
    """[left, right] mono waveforms at ``rate``, each ear resampled on its own (soxr HQ)."""
    wave, source_rate = read_stereo(path)
    channels = wave.T
    if source_rate != rate:
        channels = [soxr.resample(np.ascontiguousarray(c), source_rate, rate, quality="HQ") for c in channels]
    return [np.ascontiguousarray(c, dtype=np.float32) for c in channels]


def snapshot(work: Work, repo: str) -> Path:
    """Local directory of a pinned Hugging Face model (only the files a module needs have to be there)."""
    path = Path(work.paths()["hf_hub"]) / f"models--{repo.replace('/', '--')}" / "snapshots" / pretrained()[repo]
    if not path.is_dir():
        raise FileNotFoundError(f"{path}: run scripts/download_models.py")
    return path


def uniform_grid(frame_seconds: float, origin_seconds: float = 0.0) -> Span:
    """Frame i covers [origin + i f, origin + (i + 1) f)."""
    def span(t0: float, t1: float, n_frames: int) -> tuple[int, int]:
        return (math.floor((t0 - origin_seconds) / frame_seconds + 1e-9),
                math.ceil((t1 - origin_seconds) / frame_seconds - 1e-9))
    return span


def chunked_grid(frame_seconds: float, chunk_seconds: float, frames_per_chunk: int) -> Span:
    """Audio is encoded in chunks of ``frames_per_chunk`` frames; the last frame of a chunk ends at the chunk end."""
    def span(t0: float, t1: float, n_frames: int) -> tuple[int, int]:
        index = np.arange(n_frames + 1, dtype=np.float64)
        chunk = index // frames_per_chunk
        within = index - chunk * frames_per_chunk
        starts = chunk * chunk_seconds + within * frame_seconds
        ends = np.minimum(starts + frame_seconds, (chunk + 1) * chunk_seconds)
        tolerance = 1e-9 * frame_seconds
        first = -1 if t0 < starts[0] - tolerance else int(np.searchsorted(ends, t0 + tolerance, side="right"))
        return first, int(np.searchsorted(starts, t1 - tolerance, side="left"))
    return span


def word_window(start: float, end: float, n_frames: int, span: Span) -> tuple[int, int] | None:
    """Frames overlapping the padded word, clipped to the audio and at least one frame long; None if there are none."""
    if not (math.isfinite(start) and math.isfinite(end)) or end < start or n_frames <= 0:
        return None
    first, last = span(start - PAD_SECONDS, end + PAD_SECONDS, n_frames)
    if last <= 0 or first >= n_frames:
        return None
    a, b = max(first, 0), min(last, n_frames)
    if b - a < 1:
        a = max(0, min((a + b) // 2, n_frames - 1))
        b = a + 1
    return a, b


def read_words(work: Work) -> dict[str, list[tuple[int, float, float, bool]]]:
    """{signal_id: [(word_index, start, end, alignment failed)]}"""
    words: dict[str, list[tuple[int, float, float, bool]]] = {}
    with gzip.open(work.root / "speech" / "words_vocal2.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            words.setdefault(row["signal_id"], []).append(
                (int(row["word_index"]), float(row["start"] or "nan"), float(row["end"] or "nan"), row["failed"] == "True"))
    return words


class WordArrays:
    """emb_<name> / flags_<name> of all signals."""

    def __init__(self, work: Work, name: str, dim: int) -> None:
        directory = work.root / "word_embeddings" / "word"
        self.emb_path, self.flags_path = directory / f"emb_{name}.npy", directory / f"flags_{name}.npy"
        self.signals = work.signals()
        self.words = read_words(work)
        shape = (len(self.signals), max(s.n_words for s in self.signals))
        self.emb = np.full((*shape, 2, dim), np.nan, dtype=np.float16)
        self.flags = np.zeros((*shape, 2), dtype=np.float32)

    def done(self) -> bool:
        return self.flags_path.is_file()

    def add(self, row: int, ears: list[np.ndarray], span: Span) -> None:
        """Pool the encoder frames [T, D] of the left and right ear over the words of signal ``row``."""
        n_frames = len(ears[0])
        if len(ears[1]) != n_frames:
            raise ValueError("left and right ear differ in the number of frames")
        for index, start, end, failed in self.words[self.signals[row].signal_id]:
            window = None if failed else word_window(start, end, n_frames, span)
            if window is None:
                continue
            a, b = window
            for ear in range(2):
                self.emb[row, index, ear] = ears[ear][a:b].astype(np.float32).mean(axis=0)
            self.flags[row, index] = (1.0, (b - a) / 10.0)

    def save(self) -> None:
        self.emb_path.parent.mkdir(parents=True, exist_ok=True)
        save_array(self.emb_path, self.emb)
        save_array(self.flags_path, self.flags)                # written last: marks the pair as complete
