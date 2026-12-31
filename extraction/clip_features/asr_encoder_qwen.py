"""Clip means of block 23 of the Qwen3-ASR-1.7B audio tower (bf16, one waveform per call).

Reads   WORK/inputs.json, the recordings and WORK/stems/audio2/<id>/vocals.flac
Writes  WORK/clip_features/encoder_means/qwen3_asr_1_7b.npz   (format: asr_encoder_common)
Environment: qwen3.
"""
from __future__ import annotations

import numpy as np
import torch

from shared.workdir import parse_work
from clip_features.asr_encoder_common import encode_sources, means_path
from word_embeddings.word_pooling import snapshot

NAME = "qwen3_asr_1_7b"
BLOCK = 23


def main() -> None:
    work = parse_work(__doc__).work
    if means_path(work, NAME).is_file():
        return
    import qwen_asr  # noqa: F401  (registers the model classes in transformers)
    from transformers import AutoModel, AutoProcessor

    path = snapshot(work, "Qwen/Qwen3-ASR-1.7B")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, fix_mistral_regex=True)
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    encoder = model.thinker.audio_tower
    del model
    encoder.to("cuda").eval().requires_grad_(False)
    captured = []
    encoder.layers[BLOCK - 1].register_forward_hook(
        lambda _m, _i, out: captured.append(out[0] if isinstance(out, (tuple, list)) else out))

    def encode(waves: list[np.ndarray]) -> np.ndarray:
        means = []
        for wave in waves:
            batch = processor.feature_extractor(wave, sampling_rate=16_000, padding=True, truncation=False,
                                                return_attention_mask=True, return_tensors="pt")
            length = batch.attention_mask.sum(dim=-1).to("cuda", dtype=torch.long)
            features = batch.input_features[0, :, :int(length.item())].to("cuda", dtype=torch.bfloat16)
            captured.clear()
            with torch.inference_mode():
                encoder(features, feature_lens=length)
            frames = captured[0].float().cpu().numpy().astype(np.float16)          # half precision before the mean
            means.append(frames.astype(np.float32).mean(axis=0))
        return np.stack(means)

    encode_sources(work, NAME, encode, batch_size=2)


if __name__ == "__main__":
    main()
