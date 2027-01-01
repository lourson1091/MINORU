"""Time-averaged Qwen3-ASR audio-tower states (block 23, bf16) of the vocals of Audio1 and Audio2 (env: qwen3, GPU).

Reads  WORK/inputs.json, WORK/stems/{audio1,audio2}/<id>/vocals
Writes WORK/clip_features/hidden/qwen3_asr.npz   vocal1, vocal2: float16 (signals, 2 ears, 1024), inputs.json order
"""
from __future__ import annotations

import numpy as np
import torch

from clip_features.audio_hidden_io import hidden_path, pool_stems, save_hidden
from shared.workdir import parse_work
from speech.common import snapshot

BLOCK = 23
BATCH = 2


def main() -> None:
    work = parse_work(__doc__).work
    if hidden_path(work, "qwen3_asr").is_file():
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

    def encode(waveforms: list[np.ndarray]) -> list[np.ndarray]:
        outputs = []
        for wave in waveforms:                                   # one waveform per call
            batch = processor.feature_extractor(wave, sampling_rate=16_000, padding=True, truncation=False,
                                                return_attention_mask=True, return_tensors="pt")
            length = batch.attention_mask.sum(dim=-1).to("cuda", dtype=torch.long)
            features = batch.input_features[0, :, :int(length.item())].to("cuda", dtype=torch.bfloat16)
            captured.clear()
            with torch.inference_mode():
                encoder(features, feature_lens=length)
            outputs.append(captured[0].float().cpu().numpy().astype(np.float16))
        return outputs

    save_hidden(work, "qwen3_asr", pool_stems(work, "audio1", encode, BATCH), pool_stems(work, "audio2", encode, BATCH))


if __name__ == "__main__":
    main()
