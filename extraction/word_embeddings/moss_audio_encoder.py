"""MOSS-Audio-8B-Instruct audio encoder + audio adapter (adapter output, bf16): word embeddings of Audio1.

Reads  WORK/inputs.json, WORK/speech/words_vocal2.csv.gz, the MOSS-Audio source tree (paths.json: moss_audio_repo)
Writes WORK/word_embeddings/word/{emb,flags}_mossaudio_a1.npy     D = 4096 (format: word_pooling)
Environment: moss.
"""
from __future__ import annotations

import importlib
import json
import sys

import numpy as np
import torch
from safetensors import safe_open

from shared.workdir import parse_work
from word_embeddings.word_pooling import WordArrays, load_ears, snapshot, uniform_grid

RATE = 16000
DIM = 4096
SHARDS = {"audio_encoder": "model-00001-of-00004.safetensors", "audio_adapter": "model-00004-of-00004.safetensors"}


class Encoder:
    """Audio encoder and adapter only; the language model is never loaded."""

    def __init__(self, repo, path) -> None:
        sys.path.insert(0, str(repo))                       # the source tree imports itself as ``src``
        configuration = importlib.import_module("src.configuration_moss_audio")
        modeling = importlib.import_module("src.modeling_moss_audio")
        processing = importlib.import_module("src.processing_moss_audio")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        audio_config = configuration.MossAudioEncoderConfig.from_dict(config["audio_config"])
        modules = {"audio_encoder": modeling.MossAudioEncoder(audio_config),
                   "audio_adapter": modeling.GatedMLP(input_size=audio_config.output_dim,
                                                      hidden_size=int(config["adapter_hidden_size"]),
                                                      output_size=int(config["language_config"]["hidden_size"]))}
        for prefix, module in modules.items():
            with safe_open(str(path / SHARDS[prefix]), framework="pt", device="cpu") as shard, torch.no_grad():
                for name, target in module.state_dict().items():
                    target.copy_(shard.get_tensor(f"{prefix}.{name}").to(dtype=target.dtype))
            for parameter in module.parameters():           # parameters only: the position table stays fp32
                parameter.data = parameter.data.to(torch.bfloat16)
            module.to("cuda").eval()
        self.encoder, self.adapter = modules["audio_encoder"], modules["audio_adapter"]
        self.processor = processing.MossAudioProcessor.__new__(processing.MossAudioProcessor)      # mel features only
        self.processor.config = processing.MelConfig(mel_dtype=torch.bfloat16)
        self.processor._whisper_feature_extractor = None

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        """Frames [T, 4096] float32 of one mono waveform."""
        mel = self.processor._extract_mel(wave)             # [128, frames] bf16
        with torch.inference_mode():
            out = self.encoder(input_features=mel[None].to("cuda"),
                               feature_lens=torch.tensor([mel.shape[-1]], dtype=torch.long, device="cuda"),
                               output_deepstack_hidden_states=False)
            return self.adapter(out.last_hidden_state)[0].float().cpu().numpy()


def main() -> None:
    work = parse_work(__doc__).work
    words = WordArrays(work, "mossaudio_a1", DIM)
    if words.done():
        return
    encoder = Encoder(work.third_party("moss_audio_repo"), snapshot(work, "OpenMOSS-Team/MOSS-Audio-8B-Instruct"))
    grid = uniform_grid(0.08, origin_seconds=-0.04)
    for row, signal in enumerate(words.signals):
        words.add(row, [encoder(wave) for wave in load_ears(signal.audio1, RATE)], grid)
        if (row + 1) % 100 == 0 or row + 1 == len(words.signals):
            print(f"moss-audio: {row + 1}/{len(words.signals)}", flush=True)
    words.save()


if __name__ == "__main__":
    main()
