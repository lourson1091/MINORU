"""MiMo-V2.5-ASR transcriptions (env: moss, GPU). bf16, greedy, one ear per call, language tag <english> only.

Writes WORK/speech/transcripts/mimo_asr/{audio1,audio2_vocals}.json (format: ``speech.common``). Ear fields: text,
token_texts, token_logprobs, token_confidences, token_entropy_nats, token_entropy_normalized (of the text tokens;
entropy of the softmax over all text logits), word_confidences (always null).

The model code is the official repository (paths.json ``mimo_repo``), used unmodified through the wrappers below.

``Official.__init__`` is adapted from ``MimoAudio.__init__`` in src/mimo_audio/mimo_audio.py of MiMo-V2.5-ASR,
Copyright 2025 Xiaomi Corporation, licensed under the Apache License 2.0 (licenses/MiMo-V2.5-ASR.txt).
Changes: loads local files without accelerate / device_map, decodes greedily, records token scores, prints nothing.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import io
import math
import sys
import types
from pathlib import Path

import numpy as np

from shared.workdir import Work, parse_work
from speech.common import decode_source, per_ear, snapshot, transcript_path

REPO_ID = "XiaomiMiMo/MiMo-V2.5-ASR"
TOKENIZER_ID = "XiaomiMiMo/MiMo-Audio-Tokenizer"
MAX_NEW_TOKENS = 192
AUDIO_TAG = "<english>"
SOURCES = ("audio1", "audio2_vocals")


def _module(name: str, **members) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    module.__dict__.update(members)
    return module


def _shims() -> dict[str, types.ModuleType]:
    """Stand-ins for the two packages the official code imports and no environment has."""
    import torch
    import torch.nn.functional as F

    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                               softmax_scale=None, causal=False, window_size=(-1, -1), **extra):
        # the audio tokenizer only needs full self-attention inside each sequence segment
        if tuple(window_size) != (-1, -1) or dropout_p != 0.0 or extra:
            raise NotImplementedError("only full attention without dropout")
        out = torch.empty_like(q)  # [total, heads, head_dim]
        cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        for i in range(len(cq) - 1):
            qi = q[cq[i]:cq[i + 1]].transpose(0, 1).unsqueeze(0)
            ki = k[ck[i]:ck[i + 1]].transpose(0, 1).unsqueeze(0)
            vi = v[ck[i]:ck[i + 1]].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(qi, ki, vi, is_causal=bool(causal), scale=softmax_scale)
            out[cq[i]:cq[i + 1]] = o.squeeze(0).transpose(0, 1)
        return out

    def rearrange(x, pattern):
        if pattern.replace(" ", "") != "...d->(...)d":
            raise NotImplementedError(pattern)
        return x.reshape(-1, x.shape[-1])

    def repeat(x, pattern, d):
        if pattern.replace(" ", "") != "n->nd":
            raise NotImplementedError(pattern)
        return x[:, None].expand(-1, d)

    return {"flash_attn": _module("flash_attn", flash_attn_varlen_func=flash_attn_varlen_func, __version__="0.0-sdpa"),
            "einops": _module("einops", rearrange=rearrange, repeat=repeat, __version__="0.0")}


def _import_official(repo: Path):
    """Import <repo>/src as the package ``mimo_official``. The shims exist only during the import, so that
    Transformers does not believe flash-attention is installed."""
    import transformers  # noqa: F401
    import transformers.activations  # noqa: F401
    import transformers.generation.utils  # noqa: F401
    import transformers.modeling_utils  # noqa: F401
    import transformers.models.qwen2.modeling_qwen2  # noqa: F401

    package = types.ModuleType("mimo_official")
    package.__path__ = [str(repo / "src")]
    sys.modules["mimo_official"] = package
    shims = _shims()
    sys.modules.update(shims)
    try:
        audio = importlib.import_module("mimo_official.mimo_audio.mimo_audio")
        modeling = importlib.import_module("mimo_official.mimo_audio.modeling_mimo_audio")
    finally:
        for name in shims:
            sys.modules.pop(name, None)
    audio.random = types.SimpleNamespace(choice=lambda templates: templates[0])  # fixed ASR prompt
    return audio, modeling


class Mimo:
    def __init__(self, work: Work) -> None:
        import torch
        from transformers import AutoTokenizer, GenerationMixin

        audio, modeling = _import_official(work.third_party("mimo_repo"))
        model_path, tokenizer_path = str(snapshot(work, REPO_ID)), str(snapshot(work, TOKENIZER_ID))

        class Model(modeling.MiMoAudioForCausalLM, GenerationMixin):  # no longer inherited in recent Transformers
            _supports_cache_class = True

            def _has_unfinished_sequences(self, this_peer_finished, synced_gpus, device, cur_len=None, max_length=None):
                return GenerationMixin._has_unfinished_sequences(self, this_peer_finished, synced_gpus, device)

        class Recorder(modeling.MiMoSampler):
            """The greedy text sampler, recording log-probability and entropy of the raw logits."""

            def sample(self, scores, removed_tokens=None):
                with torch.no_grad():
                    logp = torch.log_softmax(scores.float(), dim=-1)
                    entropy = -(logp.exp() * logp).sum(-1)
                token = super().sample(scores, removed_tokens)
                chosen = int(token[0])
                self.records.append((chosen, float(logp[0, chosen]), float(entropy[0])))
                return token

        class Official(audio.MimoAudio):
            def __init__(self) -> None:  # the official __init__ without accelerate / device_map
                self.device = "cuda:0"
                self.path, self.mimo_audio_tokenizer_path = model_path, tokenizer_path
                self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
                self.padding_idx = int(self.tokenizer.pad_token_id)
                for token in ("<|sosp|>", "<|eosp|>", "<|empty|>", "<|Human|>", "<|SpeechLM|>", "<|sostm|>",
                              "<|eostm|>", "<|eot|>"):
                    if token not in self.tokenizer.get_vocab():
                        self.tokenizer.add_tokens([token], special_tokens=True)
                cv = self.tokenizer.convert_tokens_to_ids
                self.sosp_idx, self.eosp_idx, self.empty_token = cv("<|sosp|>"), cv("<|eosp|>"), cv("<|empty|>")
                self.sostm_idx, self.eostm_idx, self.eot_idx = cv("<|sostm|>"), cv("<|eostm|>"), cv("<|eot|>")
                self.im_start_idx, self.im_end_idx = cv("<|im_start|>"), cv("<|im_end|>")
                args = modeling.MiMoAudioArguments(
                    model_name_or_path=model_path, sosp_idx=self.sosp_idx, eosp_idx=self.eosp_idx,
                    empty_idx=self.empty_token, sostm_idx=self.sostm_idx, eostm_idx=self.eostm_idx,
                    eot_idx=self.eot_idx)
                self.model = Model.from_pretrained(model_path, args=args, torch_dtype=torch.bfloat16,
                                                   local_files_only=True)
                self.model.to(self.device)
                self.group_size = self.model.config.group_size
                self.audio_channels = self.model.config.audio_channels
                self.delay_pattern = self.model.config.delay_pattern
                self.vocab_size = self.model.config.vocab_size
                self.speech_zeroemb_idx = self.model.speech_empty_ids
                self.model.eval()
                self.generate_kwargs = {"max_length": 8192, "eos_token_id": self.tokenizer.eos_token_id,
                                        "pad_token_id": self.tokenizer.pad_token_id}
                self.recorder = Recorder(do_sample=False, temperature=1.0, top_p=1.0)
                audio_sampler = modeling.MiMoSampler(do_sample=False, temperature=1.0, top_p=1.0)  # greedy, too
                self.task_sampler_configs = {"asr": {"global": self.recorder, "local": audio_sampler}}
                self.mimo_audio_tokenizer = audio.MiMoAudioTokenizer.from_pretrained(tokenizer_path)
                self.mimo_audio_tokenizer.eval().bfloat16().to(self.device)
                c = self.mimo_audio_tokenizer.config
                self.mel_transform = audio.MelSpectrogram(
                    sample_rate=c.sampling_rate, n_fft=c.nfft, hop_length=c.hop_length, win_length=c.window_size,
                    f_min=c.fmin, f_max=c.fmax, n_mels=c.n_mels, power=1.0, center=True).to(self.device)

        self.stopper = modeling.MiMoStopper
        with contextlib.redirect_stdout(io.StringIO()):
            self.m = Official()
        m = self.m
        self.sample_rate = int(m.mimo_audio_tokenizer.config.sampling_rate)
        self.log_vocab = math.log(int(m.model.config.vocab_size))
        tk = m.tokenizer
        self.special = {int(i) for i in tk.all_special_ids} | {int(i) for i in tk.added_tokens_decoder} | {
            m.empty_token, m.eot_idx, m.eostm_idx, m.im_end_idx, m.im_start_idx, m.sosp_idx, m.eosp_idx, m.sostm_idx,
            int(tk.eos_token_id)}

    def transcribe(self, waveform: np.ndarray) -> dict:
        import torch

        m = self.m
        m.recorder.records = []
        stopping = [self.stopper(stop_tokens=[m.tokenizer.eos_token_id, m.im_end_idx], group_size=m.group_size,
                                 audio_channels=m.audio_channels)]
        x = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
        with contextlib.redirect_stdout(io.StringIO()):  # the official forward prints the text
            input_ids = m.get_asr_sft_prompt(x, AUDIO_TAG)
            text = m.forward(input_ids, stopping_criteria=stopping, max_new_tokens=MAX_NEW_TOKENS, task_name="asr")
        text = text.strip()
        for tag in ("<|empty|>", "<|eot|>", "<|eostm|>"):
            text = text.replace(tag, "")
        if "<chinese>" in text or "<english>" in text:
            text = text.replace("<chinese>", "").replace("<english>", "").strip()
        kept = [r for r in m.recorder.records if r[0] not in self.special]
        return {"text": text,
                "token_texts": [m.tokenizer.decode([token], skip_special_tokens=False) for token, _, _ in kept],
                "token_logprobs": [logp for _, logp, _ in kept],
                "token_confidences": [math.exp(logp) for _, logp, _ in kept],
                "token_entropy_nats": [entropy for _, _, entropy in kept],
                "token_entropy_normalized": [entropy / self.log_vocab for _, _, entropy in kept],
                "word_confidences": None}


def main() -> None:
    work = parse_work(__doc__).work
    sources = [s for s in SOURCES if not transcript_path(work, "mimo_asr", s).is_file()]
    if not sources:
        return
    model = Mimo(work)
    for source in sources:
        decode_source(work, "mimo_asr", source, 1, per_ear(lambda waves: [model.transcribe(waves[0])]),
                      rate=model.sample_rate)


if __name__ == "__main__":
    main()
