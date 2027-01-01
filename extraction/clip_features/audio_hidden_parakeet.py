"""Time-averaged Parakeet-TDT encoder states (block 20, bf16) of the vocals of Audio1 and Audio2 (env: nemo, GPU).

Reads  WORK/inputs.json, WORK/stems/{audio1,audio2}/<id>/vocals
Writes WORK/clip_features/hidden/parakeet_tdt.npz   vocal1, vocal2: float16 (signals, 2 ears, 1024), inputs.json order
"""
from __future__ import annotations

import numpy as np
import torch

from clip_features.audio_hidden_io import hidden_path, pool_stems, save_hidden
from shared.workdir import parse_work, pretrained

REPO_ID = "nvidia/parakeet-tdt-0.6b-v2"
CHECKPOINT = "parakeet-tdt-0.6b-v2.nemo"
BLOCK = 20
BATCH = 2                                                        # signals; their ears share one padded batch


def main() -> None:
    work = parse_work(__doc__).work
    if hidden_path(work, "parakeet_tdt").is_file():
        return
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import ASRModel

    checkpoint = hf_hub_download(repo_id=REPO_ID, filename=CHECKPOINT, revision=pretrained()[REPO_ID],
                                 cache_dir=work.paths()["hf_hub"], local_files_only=True)
    full = ASRModel.restore_from(restore_path=checkpoint, map_location="cpu")
    preprocessor, encoder = full.preprocessor, full.encoder
    preprocessor.featurizer.dither = 0.0
    preprocessor.featurizer.pad_to = 0
    del full
    preprocessor.to("cuda").eval()
    encoder.to(device="cuda", dtype=torch.bfloat16).eval()
    captured = []
    encoder.layers[BLOCK - 1].register_forward_hook(
        lambda _m, _i, out: captured.append(out[0] if isinstance(out, (tuple, list)) else out))

    def encode(waveforms: list[np.ndarray]) -> list[np.ndarray]:
        lengths = torch.tensor([w.shape[0] for w in waveforms], dtype=torch.long)
        signals = torch.zeros((len(waveforms), int(lengths.max())), dtype=torch.float32)
        for index, wave in enumerate(waveforms):
            signals[index, :wave.shape[0]] = torch.from_numpy(wave)
        captured.clear()
        with torch.inference_mode():
            processed, processed_lengths = preprocessor(input_signal=signals.to("cuda"), length=lengths.to("cuda"))
            encoded = encoder(audio_signal=processed.to(dtype=torch.bfloat16), length=processed_lengths)
        hidden = captured[0]
        if hidden.shape[-1] != 1024:
            hidden = hidden.transpose(1, 2)
        return [hidden[i, :int(n)].float().cpu().numpy().astype(np.float16) for i, n in enumerate(encoded[1].tolist())]

    save_hidden(work, "parakeet_tdt", pool_stems(work, "audio1", encode, BATCH), pool_stems(work, "audio2", encode, BATCH))


if __name__ == "__main__":
    main()
