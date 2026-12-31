"""MiMo audio tokenizer encoder of MiMo-V2.5-ASR (final layer norm, 50 Hz, bf16): word embeddings of Audio1.

Reads  WORK/inputs.json, WORK/speech/words_vocal2.csv.gz, the MiMo-V2.5-ASR source tree (paths.json: mimo_repo)
Writes WORK/word_embeddings/word/{emb,flags}_mimo_a1.npy     D = 1280 (format: word_pooling)
Environment: moss.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from shared.workdir import parse_work
from word_embeddings.word_pooling import WordArrays, load_ears, snapshot, uniform_grid

RATE = 24000
DIM = 1280
CHUNK = 30 * RATE               # the tokenizer encodes 30 s at a time


def _flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                       softmax_scale=None, causal=False, window_size=(-1, -1)):
    """``flash_attn_varlen_func`` with torch's attention, one packed sequence at a time."""
    if tuple(window_size) != (-1, -1) or dropout_p != 0.0:
        raise NotImplementedError("only full attention without dropout")
    out = torch.empty_like(q)                                      # [total frames, heads, head dim]
    cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for i in range(len(cq) - 1):
        qi = q[cq[i]:cq[i + 1]].transpose(0, 1).unsqueeze(0)
        ki = k[ck[i]:ck[i + 1]].transpose(0, 1).unsqueeze(0)
        vi = v[ck[i]:ck[i + 1]].transpose(0, 1).unsqueeze(0)
        attended = F.scaled_dot_product_attention(qi, ki, vi, is_causal=bool(causal), scale=softmax_scale)
        out[cq[i]:cq[i + 1]] = attended.squeeze(0).transpose(0, 1)
    return out


def _unused(*_args, **_kwargs):
    raise NotImplementedError("einops is not needed by the encoder")


def _import_tokenizer(repo):
    """Import ``<repo>/src/mimo_audio_tokenizer``. flash_attn and einops, imported at module level there, are
    replaced by stand-ins while importing if they are not installed."""
    importlib.import_module("transformers.models.qwen2.modeling_qwen2")     # imported before the stand-ins exist
    importlib.import_module("transformers.generation.utils")
    package = types.ModuleType("mimo_source")
    package.__path__ = [str(repo / "src")]
    sys.modules["mimo_source"] = package
    stand_ins = {"flash_attn": {"flash_attn_varlen_func": _flash_attn_varlen},
                 "einops": {"rearrange": _unused, "repeat": _unused}}
    added = []
    for name, members in stand_ins.items():
        try:
            importlib.import_module(name)
        except ImportError:
            module = types.ModuleType(name)
            module.__spec__ = importlib.machinery.ModuleSpec(name, None)
            vars(module).update(members)
            sys.modules[name] = module
            added.append(name)
    try:
        return importlib.import_module("mimo_source.mimo_audio_tokenizer")
    finally:
        for name in added:
            del sys.modules[name]


def main() -> None:
    work = parse_work(__doc__).work
    words = WordArrays(work, "mimo_a1", DIM)
    if words.done():
        return
    package = _import_tokenizer(work.third_party("mimo_repo"))
    tokenizer = package.MiMoAudioTokenizer.from_pretrained(snapshot(work, "XiaomiMiMo/MiMo-Audio-Tokenizer"))
    tokenizer.eval().bfloat16()
    config = tokenizer.config
    encoder = tokenizer.encoder.to("cuda")
    del tokenizer
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=config.sampling_rate, n_fft=config.nfft, hop_length=config.hop_length, win_length=config.window_size,
        f_min=config.fmin, f_max=config.fmax, n_mels=config.n_mels, power=1.0, center=True).to("cuda")
    captured = []
    encoder.layer_norm.register_forward_hook(
        lambda _m, _i, out: captured.append((out[0] if isinstance(out, tuple) else out).detach().clone()))

    def encode(wave: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(wave).to("cuda")
        parts, start = [], 0
        with torch.inference_mode():
            while start < len(wave):
                end = min(start + CHUNK, len(wave))
                if 0 < len(wave) - end < config.nfft:           # a tail shorter than one window joins this chunk
                    end = len(wave)
                chunk = x[start:end]
                if chunk.shape[-1] < config.nfft:
                    chunk = F.pad(chunk, (0, config.nfft - chunk.shape[-1]))
                mel = torch.log(torch.clip(mel_transform(chunk[None, :]), min=1e-7)).squeeze().transpose(0, 1)
                captured.clear()
                encoder.encode(input_features=mel, input_lens=torch.tensor([mel.shape[0]], device="cuda"), use_quantizer=False)
                parts.append(captured[0].float())
                start = end
            return torch.cat(parts, dim=0).cpu().numpy()

    grid = uniform_grid(0.02, origin_seconds=-0.01)
    for row, signal in enumerate(words.signals):
        words.add(row, [encode(wave) for wave in load_ears(signal.audio1, RATE)], grid)
        if (row + 1) % 100 == 0 or row + 1 == len(words.signals):
            print(f"mimo: {row + 1}/{len(words.signals)}", flush=True)
    words.save()


if __name__ == "__main__":
    main()
