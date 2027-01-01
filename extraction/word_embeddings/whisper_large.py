"""Whisper-large-v3 encoder (block 32, bf16): word embeddings and whole-clip means of Audio1 and the Audio2 vocals.

Reads  WORK/inputs.json, WORK/stems/audio2/<id>/vocals.flac, WORK/speech/words_vocal2.csv.gz
Writes WORK/word_embeddings/word/{emb,flags}_a1.npy, {emb,flags}_v2.npy          (format: word_pooling)
       WORK/word_embeddings/word/emb_g_a1.npy, emb_g_v2.npy   float16 (signals, 2 ears, 1280): mean over all frames
Environment: main.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperModel

from shared.workdir import parse_work, save_array
from word_embeddings.word_pooling import WordArrays, load_ears, snapshot, uniform_grid

RATE = 16000
BLOCK = 32                      # 1-based encoder block; its output is taken before the final layer norm
DIM = 1280
SIGNALS_PER_CALL = 2            # up to 4 waveforms per encoder call


class _Captured(Exception):
    pass


class Encoder:
    def __init__(self, path) -> None:
        self.extractor = WhisperFeatureExtractor.from_pretrained(path, local_files_only=True)
        model = WhisperModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
        self.encoder = model.encoder.to("cuda").eval()
        self.encoder.layers[BLOCK - 1].register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self.hidden = output[0] if isinstance(output, (tuple, list)) else output
        raise _Captured

    def __call__(self, waves: list[np.ndarray]) -> list[np.ndarray]:
        """Frames [T, 1280] float32 of each waveform, without the padding frames."""
        batch = self.extractor(waves, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            try:
                self.encoder(input_features=batch.input_features.to("cuda", dtype=torch.bfloat16))
            except _Captured:
                pass
        hidden = self.hidden.float()
        frames = []
        for i, wave in enumerate(waves):
            valid = (math.ceil(len(wave) / 160) + 1) // 2           # mel hop 160 samples, then stride 2
            frames.append(hidden[i, :valid].cpu().numpy())
        return frames


def main() -> None:
    work = parse_work(__doc__).work
    words = {name: WordArrays(work, name, DIM) for name in ("a1", "v2")}
    directory = work.root / "word_embeddings" / "word"
    paths = {name: directory / f"emb_g_{name}.npy" for name in words}
    if all(w.done() for w in words.values()) and all(p.is_file() for p in paths.values()):
        return
    signals = work.signals()
    clip = {name: np.full((len(signals), 2, DIM), np.nan, dtype=np.float16) for name in words}
    vocals = [work.stem("audio2", s.signal_id) for s in signals]
    # Batches are formed in the order of the vocal file's content hash, so that signals sharing the same vocals encode them once.
    keys = [hashlib.sha256(p.read_bytes()).hexdigest() for p in vocals]
    order = sorted(range(len(signals)), key=lambda i: (keys[i], signals[i].signal_id))

    encoder = Encoder(snapshot(work, "openai/whisper-large-v3"))
    cache: dict[str, list[np.ndarray]] = {}
    for first in range(0, len(order), SIGNALS_PER_CALL):
        if first % 400 == 0:                                        # the training features reset the reuse every 400
            cache = {}
        group = order[first:first + SIGNALS_PER_CALL]
        waves, owners = [], []
        for i in group:
            waves += load_ears(signals[i].audio1, RATE)
            owners += [("a1", i)] * 2
            if keys[i] not in cache and ("v2", keys[i]) not in owners:
                waves += load_ears(vocals[i], RATE)
                owners += [("v2", keys[i])] * 2
        audio1: dict[int, list[np.ndarray]] = {}
        for (source, owner), frames in zip(owners, encoder(waves)):
            (audio1 if source == "a1" else cache).setdefault(owner, []).append(frames)
        for i in group:
            for name, ears in (("a1", audio1[i]), ("v2", cache[keys[i]])):
                words[name].add(i, ears, uniform_grid(0.02))
                for ear in range(2):
                    clip[name][i, ear] = ears[ear].mean(axis=0)
        cache = {keys[group[-1]]: cache[keys[group[-1]]]}
        print(f"whisper-large-v3: {min(first + SIGNALS_PER_CALL, len(order))}/{len(order)}", flush=True)

    directory.mkdir(parents=True, exist_ok=True)
    for name in words:
        save_array(paths[name], clip[name])
        words[name].save()


if __name__ == "__main__":
    main()
