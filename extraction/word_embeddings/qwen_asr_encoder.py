"""Qwen3-ASR-1.7B audio tower (block 23, bf16): word embeddings of Audio1.

Reads  WORK/inputs.json, WORK/speech/words_vocal2.csv.gz
Writes WORK/word_embeddings/word/{emb,flags}_qwen_a1.npy     D = 1024 (format: word_pooling)
Environment: qwen3.
"""
from __future__ import annotations

import numpy as np
import soxr
import torch

from shared.audio import read_stereo
from shared.workdir import parse_work
from word_embeddings.word_pooling import WordArrays, chunked_grid, snapshot

RATE = 16000
BLOCK = 23
DIM = 1024


def main() -> None:
    work = parse_work(__doc__).work
    words = WordArrays(work, "qwen_a1", DIM)
    if words.done():
        return
    import qwen_asr  # noqa: F401  (registers the model classes in transformers)
    from transformers import AutoModel, AutoProcessor

    path = snapshot(work, "Qwen/Qwen3-ASR-1.7B")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, fix_mistral_regex=True)
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    encoder = model.thinker.audio_tower
    del model
    encoder.to("cuda").eval()
    captured = []
    encoder.layers[BLOCK - 1].register_forward_hook(
        lambda _m, _i, out: captured.append(out[0] if isinstance(out, (tuple, list)) else out))
    # 80 ms frames in 1 s chunks of 13 frames (the 13th covers 40 ms)
    grid = chunked_grid(0.08, 1.0, 13)

    def encode(wave: np.ndarray) -> np.ndarray:
        batch = processor.feature_extractor(wave, sampling_rate=RATE, padding=True, truncation=False,
                                            return_attention_mask=True, return_tensors="pt")
        length = batch.attention_mask.sum(dim=-1).to("cuda", dtype=torch.long)
        features = batch.input_features[0, :, :int(length.item())].to("cuda", dtype=torch.bfloat16)
        captured.clear()
        with torch.inference_mode():
            encoder(features, feature_lens=length)          # one waveform per call
        return captured[0].float().cpu().numpy().astype(np.float16)

    for row, signal in enumerate(words.signals):
        wave, rate = read_stereo(signal.audio1)
        if rate != RATE:
            wave = soxr.resample(wave, rate, RATE, quality="HQ")         # both channels in one call
        words.add(row, [encode(np.ascontiguousarray(wave[:, ear], dtype=np.float32)) for ear in range(2)], grid)
        if (row + 1) % 100 == 0 or row + 1 == len(words.signals):
            print(f"qwen3-asr: {row + 1}/{len(words.signals)}", flush=True)
    words.save()


if __name__ == "__main__":
    main()
