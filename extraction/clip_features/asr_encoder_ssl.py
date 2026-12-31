"""Clip means of one encoder block of four audio encoders.

whisper_large_v3  block 32, bf16, 16 kHz, 8 recordings per call
wavlm_large       block 21, bf16, 16 kHz, 8 recordings per call
mert_v1_330m      block  9, bf16, 24 kHz, 8 recordings per call
muq_large         block 11, fp32, 24 kHz, waveforms of equal length per call (within 8 recordings)

Reads   WORK/inputs.json, the recordings and WORK/stems/audio2/<id>/vocals.flac
Writes  WORK/clip_features/encoder_means/<model>.npz   (format: asr_encoder_common)
Environment: ssl, with the site-packages of the main environment on PYTHONPATH.
"""
from __future__ import annotations

import gc

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel, WhisperFeatureExtractor, WhisperModel

from shared.workdir import Work, parse_work
from clip_features.asr_encoder_common import encode_sources, means_path
from word_embeddings.muq_encoder import _muq_class
from word_embeddings.word_pooling import snapshot

BATCH = 8
DEVICE = "cuda"


class _Captured(Exception):
    pass


class Block:
    """Keeps the output of one encoder block and stops the forward pass there."""

    def __init__(self, layer: torch.nn.Module) -> None:
        layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        self.hidden = output[0] if isinstance(output, (tuple, list)) else output
        raise _Captured

    def __call__(self, forward) -> torch.Tensor:
        with torch.inference_mode():
            try:
                forward()
            except _Captured:
                pass
        return self.hidden


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(device=hidden.device, dtype=torch.bool)
    counts = mask.sum(dim=1).clamp(min=1)
    return (hidden.float() * mask.unsqueeze(-1)).sum(dim=1) / counts.unsqueeze(-1).float()


def whisper(path):
    extractor = WhisperFeatureExtractor.from_pretrained(path, local_files_only=True)
    full = WhisperModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    encoder = full.encoder.to(DEVICE).eval().requires_grad_(False)
    block = Block(encoder.layers[32 - 1])

    def encode(waves: list[np.ndarray]) -> np.ndarray:
        batch = extractor(waves, sampling_rate=16_000, return_tensors="pt", return_attention_mask=True)
        features = batch.input_features.to(DEVICE, dtype=torch.bfloat16)
        valid = (batch.attention_mask.sum(dim=-1).to(DEVICE) + 1) // 2          # the second convolution has stride 2
        hidden = block(lambda: encoder(input_features=features))
        mask = torch.arange(hidden.shape[1], device=hidden.device)[None, :] < valid[:, None]
        return masked_mean(hidden, mask).float().cpu().numpy()

    return encode


def waveform_encoder(path, layer: int, rate: int, remote_code: bool):
    """WavLM / MERT."""
    processor = AutoFeatureExtractor.from_pretrained(path, local_files_only=True, trust_remote_code=remote_code)
    model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=remote_code,
                                      dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.to(DEVICE).eval().requires_grad_(False)
    block = Block(model.encoder.layers[layer - 1])

    def encode(waves: list[np.ndarray]) -> np.ndarray:
        batch = processor(waves, sampling_rate=rate, padding=True, truncation=False, return_attention_mask=True,
                          return_tensors="pt")
        values = batch.input_values.to(DEVICE, dtype=torch.bfloat16)
        samples = batch.attention_mask.to(DEVICE, dtype=torch.long)
        hidden = block(lambda: model(input_values=values, attention_mask=samples, output_hidden_states=False,
                                     return_dict=True))
        mask = model._get_feature_vector_attention_mask(hidden.shape[1], samples)
        return masked_mean(hidden, mask).float().cpu().numpy()

    return encode


def muq(path):
    model = _muq_class().from_pretrained(path, local_files_only=True, strict=True)
    model.model.conformer.config._attn_implementation = "eager"         # the attention the package was written for
    model.to(device=DEVICE, dtype=torch.float32).eval().requires_grad_(False)
    block = Block(model.model.conformer.layers[11 - 1])

    def encode(waves: list[np.ndarray]) -> np.ndarray:
        groups: dict[int, list[int]] = {}
        for i, wave in enumerate(waves):
            groups.setdefault(len(wave), []).append(i)
        means: list = [None] * len(waves)
        for indices in groups.values():
            values = torch.stack([torch.from_numpy(waves[i]) for i in indices]).to(DEVICE, dtype=torch.float32)
            hidden = block(lambda: model(values, output_hidden_states=False))
            pooled = masked_mean(hidden, torch.ones(hidden.shape[:2], dtype=torch.bool))
            for j, i in enumerate(indices):
                means[i] = pooled[j]
        return torch.stack(means).float().cpu().numpy()

    return encode


MODELS = {
    "whisper_large_v3": ("openai/whisper-large-v3", whisper, 16_000),
    "wavlm_large": ("microsoft/wavlm-large", lambda p: waveform_encoder(p, 21, 16_000, False), 16_000),
    "mert_v1_330m": ("m-a-p/MERT-v1-330M", lambda p: waveform_encoder(p, 9, 24_000, True), 24_000),
    "muq_large": ("OpenMuQ/MuQ-large-msd-iter", muq, 24_000),
}


def main() -> None:
    work: Work = parse_work(__doc__).work
    for name, (repo, load, rate) in MODELS.items():
        if means_path(work, name).is_file():
            continue
        encode_sources(work, name, load(snapshot(work, repo)), BATCH, rate)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
