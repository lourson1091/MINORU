"""Listener-Response Model: Whisper-small fine-tuned on what listeners typed; lyrics are scored with teacher forcing.

Input: Audio1 (hearing-loss simulated signal, 44.1 kHz), severity, lyrics. float32, one sample at a time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .features import SEVERITIES

BASE_MODEL = "openai/whisper-small"
BASE_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
N_FRAMES = 1200                      # first 12 s of Whisper frames
TASK = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
SEV_TEXT = [" no loss", " mild", " moderate"]
FOLDS = 5


def _mel(path: str, extractor, device: str) -> np.ndarray:
    import soundfile as sf
    import torchaudio

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != 44100:
        raise ValueError(f"{path}: sample rate {sr}, expected 44100")
    wave = torchaudio.functional.resample(torch.from_numpy(x.mean(axis=1)).to(device), 44100, 16000).cpu().numpy()
    f = extractor([wave], sampling_rate=16000, return_tensors="np", device=device)["input_features"]
    return f[:, :, :N_FRAMES].astype(np.float16).astype(np.float32)        # float16 round trip as in training


def _load_base(device: str, base_model: str):
    from torch import nn
    from transformers import WhisperForConditionalGeneration

    m = WhisperForConditionalGeneration.from_pretrained(base_model, revision=BASE_REVISION, dtype=torch.float32)
    enc = m.model.encoder
    n_pos = N_FRAMES // 2
    old = enc.embed_positions.weight.data[:n_pos].clone()
    enc.embed_positions = nn.Embedding(n_pos, old.shape[1])
    enc.embed_positions.weight.data.copy_(old)
    enc.config.max_source_positions = n_pos
    enc.max_source_positions = n_pos
    return m.to(device).eval()


def predict(weights: str | Path, audio: list[str], prompts: list[str], severity: list[str], device: str = "cpu", base_model: str = BASE_MODEL) -> np.ndarray:
    """-> P_listener [n]: per fold model, teacher-forced word probabilities -> per-severity linear calibration -> clip; mean of 5."""
    from transformers import WhisperFeatureExtractor, WhisperTokenizer

    weights = Path(weights)
    cal = json.loads((weights / "calibration.json").read_text())           # [fold][severity] = [a, b]
    tok = WhisperTokenizer.from_pretrained(base_model, revision=BASE_REVISION)
    extractor = WhisperFeatureExtractor.from_pretrained(base_model, revision=BASE_REVISION)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    head = [tok.convert_tokens_to_ids("<|startofprev|>")]
    task = tok.convert_tokens_to_ids(TASK)
    sev_ids = [tok.encode(s, add_special_tokens=False) for s in SEV_TEXT]
    rows = []
    for prompt, sev in zip(prompts, severity):
        s = SEVERITIES.index(sev)
        ids = head + sev_ids[s] + task
        spans = []
        for word in prompt.split():
            t = tok.encode(" " + word, add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(t)))
            ids += t
        ids.append(eot)
        rows.append((ids, spans, s))
    mels = [_mel(p, extractor, device) for p in audio]
    model = _load_base(device, base_model)
    out = np.zeros((FOLDS, len(rows)))
    for k in range(FOLDS):
        state = {n: v.float() for n, v in load_file(str(weights / f"fold{k}.safetensors")).items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or set(missing) - {"proj_out.weight"}:
            raise RuntimeError(f"listener fold {k}: state does not match (missing {missing[:3]}, unexpected {unexpected[:3]})")
        model.tie_weights()
        for i, ((ids, spans, s), mel) in enumerate(zip(rows, mels)):
            inp = torch.tensor([ids[:-1]], device=device)
            tgt = torch.tensor([ids[1:]], device=device)
            with torch.inference_mode():
                enc = model.model.encoder(torch.from_numpy(mel).to(device)).last_hidden_state
                dec = model.model.decoder(input_ids=inp, encoder_hidden_states=enc).last_hidden_state
                logp = torch.log_softmax(model.proj_out(dec).float(), dim=-1)
                lp = logp.gather(-1, tgt[..., None])[0, :, 0].cpu().numpy()
            word_lp = np.array([lp[a - 1: b - 1].sum() for a, b in spans], np.float32)
            raw = 100.0 * np.mean(np.exp(word_lp))
            a, b = cal[k][s]
            out[k, i] = np.clip(a + b * raw, 0, 100)
    return out.mean(axis=0)
