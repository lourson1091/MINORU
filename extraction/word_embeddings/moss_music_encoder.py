"""MOSS-Music-8B-Thinking audio encoder (block 32, bf16): word embeddings of Audio1 and the Audio2 vocal stem.

Reads  WORK/inputs.json, WORK/stems/audio2/<id>/vocals.flac, WORK/speech/words_vocal2.csv.gz
Writes WORK/word_embeddings/word/{emb,flags}_moss_a1.npy, {emb,flags}_moss_v.npy     D = 1280 (format: word_pooling)
Environment: moss.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types

import numpy as np
import soxr
import torch
from safetensors import safe_open
from transformers import WhisperConfig

from shared.audio import read_stereo
from shared.workdir import parse_work
from word_embeddings.word_pooling import WordArrays, load_ears, snapshot, uniform_grid

RATE = 16000
BLOCK = 32
DIM = 1280
SHARD = "model-00001-of-00004.safetensors"      # holds the whole audio encoder


def _load_module(path, name: str):
    """Import a module of the model repository (its relative imports need a package)."""
    package = "moss_music_remote"
    if package not in sys.modules:
        sys.modules[package] = types.ModuleType(package)
        sys.modules[package].__path__ = [str(path)]
    spec = importlib.util.spec_from_file_location(f"{package}.{name}", path / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Encoder:
    """Only the audio encoder is built and loaded (not the language model)."""

    def __init__(self, path) -> None:
        modeling = _load_module(path, "modeling_moss_music")
        processing = _load_module(path, "processing_moss_music")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))["audio_config"]
        self.encoder = modeling.MossMusicEncoder(WhisperConfig(**config)).to(dtype=torch.bfloat16)
        with safe_open(path / SHARD, framework="pt", device="cpu") as shard, torch.no_grad():
            tensors = dict(self.encoder.state_dict())
            # not part of the state dict, but the checkpoint stores it
            tensors["embed_positions.inv_timescales"] = self.encoder.embed_positions.inv_timescales
            for name, target in tensors.items():
                target.copy_(shard.get_tensor(f"audio_encoder.{name}").to(dtype=target.dtype))
        self.processor = processing.MossMusicProcessor.__new__(processing.MossMusicProcessor)       # mel features only
        self.processor.config = processing.MelConfig(mel_dtype=torch.bfloat16)
        self.processor._whisper_feature_extractor = None
        self.encoder.to("cuda").eval()
        self.captured = []
        self.encoder.layers[BLOCK - 1].register_forward_hook(
            lambda _m, _i, out: self.captured.append(out[0] if isinstance(out, (tuple, list)) else out))

    def __call__(self, waves: list[np.ndarray], wanted: int) -> list[np.ndarray]:
        """Frames [T, 1280] float16 of the first ``wanted`` waveforms.

        Waveforms with the same number of mel frames form one batch (no padding); the others of the list only take
        part in the batches of the wanted ones.
        """
        mels = [self.processor._extract_mel(w) for w in waves]
        groups: dict[int, list[int]] = {}
        for i, mel in enumerate(mels):
            groups.setdefault(int(mel.shape[-1]), []).append(i)
        out: dict[int, np.ndarray] = {}
        for n_mel, members in groups.items():
            if min(members) >= wanted:
                continue
            batch = torch.stack([mels[i] for i in members]).to("cuda")
            lengths = torch.full((len(members),), n_mel, dtype=torch.long, device="cuda")
            valid = n_mel
            for _ in range(3):                                      # three stride-2 convolutions
                valid = (valid - 1) // 2 + 1
            self.captured.clear()
            with torch.inference_mode():
                self.encoder(input_features=batch, feature_lens=lengths, output_deepstack_hidden_states=False)
            hidden = self.captured[0]
            if hidden.ndim == 3 and hidden.shape[-1] != DIM:
                hidden = hidden.transpose(0, 1)
            for row, i in enumerate(members):
                out[i] = hidden[row, :valid].float().cpu().numpy().astype(np.float16)
        return [out[i] for i in range(wanted)]


def _streams(path) -> list[np.ndarray]:
    """[left, right] at 16 kHz, both channels resampled in one call (as the Audio1 features were made)."""
    wave, rate = read_stereo(path)
    if rate != RATE:
        wave = soxr.resample(wave, rate, RATE, quality="HQ")
    return [np.ascontiguousarray(wave[:, ear], dtype=np.float32) for ear in range(2)]


def main() -> None:
    work = parse_work(__doc__).work
    audio1, vocal = WordArrays(work, "moss_a1", DIM), WordArrays(work, "moss_v", DIM)
    if audio1.done() and vocal.done():
        return
    encoder = Encoder(snapshot(work, "OpenMOSS-Team/MOSS-Music-8B-Thinking"))
    grid = uniform_grid(0.08)
    for row, signal in enumerate(audio1.signals):
        # Audio2 is passed along with Audio1: equally long waveforms are encoded in one batch.
        audio1.add(row, encoder(_streams(signal.audio1) + _streams(signal.audio2), wanted=2), grid)
        vocal.add(row, encoder(load_ears(work.stem("audio2", signal.signal_id), RATE), wanted=2), grid)
        if (row + 1) % 100 == 0 or row + 1 == len(audio1.signals):
            print(f"moss-music: {row + 1}/{len(audio1.signals)}", flush=True)
    audio1.save()
    vocal.save()


if __name__ == "__main__":
    main()
