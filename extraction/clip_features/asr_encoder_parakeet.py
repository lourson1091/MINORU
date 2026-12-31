"""Clip means of block 20 of the Parakeet-TDT-0.6B-v2 encoder (bf16, 2 recordings = 4 padded waveforms per call).

Reads   WORK/inputs.json, the recordings and WORK/stems/audio2/<id>/vocals.flac
Writes  WORK/clip_features/encoder_means/parakeet_tdt_0_6b_v2.npz   (format: asr_encoder_common)
Environment: nemo.
"""
from __future__ import annotations

import gc

import numpy as np
import torch

from shared.workdir import parse_work
from clip_features.asr_encoder_common import encode_sources, means_path
from word_embeddings.word_pooling import snapshot

NAME = "parakeet_tdt_0_6b_v2"
BLOCK = 20


def main() -> None:
    work = parse_work(__doc__).work
    if means_path(work, NAME).is_file():
        return
    from nemo.collections.asr.models import ASRModel

    checkpoint = snapshot(work, "nvidia/parakeet-tdt-0.6b-v2") / "parakeet-tdt-0.6b-v2.nemo"
    model = ASRModel.restore_from(restore_path=str(checkpoint), map_location="cpu")
    preprocessor, encoder = model.preprocessor, model.encoder
    preprocessor.featurizer.dither = 0.0                        # deterministic features without extra padding
    preprocessor.featurizer.pad_to = 0
    del model
    gc.collect()
    preprocessor.to("cuda").eval().requires_grad_(False)
    encoder.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    captured = []
    encoder.layers[BLOCK - 1].register_forward_hook(
        lambda _m, _i, out: captured.append(out[0] if isinstance(out, (tuple, list)) else out))

    def encode(waves: list[np.ndarray]) -> np.ndarray:
        lengths = torch.tensor([len(w) for w in waves], dtype=torch.long)
        signals = torch.zeros((len(waves), int(lengths.max())), dtype=torch.float32)
        for i, wave in enumerate(waves):
            signals[i, :len(wave)] = torch.from_numpy(wave)
        captured.clear()
        with torch.inference_mode():
            features, feature_lengths = preprocessor(input_signal=signals.to("cuda"), length=lengths.to("cuda"))
            valid = encoder(audio_signal=features.to(dtype=torch.bfloat16), length=feature_lengths)[1]
        means = []
        for i, length in enumerate(valid.tolist()):
            frames = captured[0][i, :int(length)].float().cpu().numpy().astype(np.float16)   # half precision first
            means.append(frames.astype(np.float32).mean(axis=0))
        return np.stack(means)

    encode_sources(work, NAME, encode, batch_size=2)


if __name__ == "__main__":
    main()
