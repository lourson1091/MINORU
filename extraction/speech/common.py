"""Helpers shared by the speech-model steps.

Inputs of every step, per signal (``SOURCES``): the two recordings (``audio1``, ``audio2``) and their vocal stems
(``audio1_vocals``, ``audio2_vocals``). Each ear is processed on its own; there is no downmix.

Transcriptions: WORK/speech/transcripts/<model>/<source>.json
    {signal_id: {"source_sample_rate": int, "sample_rate": int, "samples": int, "ears": {"left": ear, "right": ear}}}
    sample_rate / samples: the waveform the model was given (16000 Hz except for MiMo)
    ear = {"text": str, ...plus the token statistics listed in the module that wrote the file}
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import soxr

from shared.workdir import Signal, Work, pretrained

SOURCES = ("audio1", "audio1_vocals", "audio2_vocals", "audio2")
EARS = ("left", "right")


def source_path(work: Work, signal: Signal, source: str) -> Path:
    if source in ("audio1", "audio2"):
        return getattr(signal, source)
    return work.stem(source.removesuffix("_vocals"), signal.signal_id)


def load_ears(path: Path, rate: int = 16_000) -> tuple[np.ndarray, int]:
    """(2, samples) float32 at ``rate`` (soxr HQ, ear by ear) and the sample rate of the file."""
    audio, source_rate = sf.read(path, always_2d=True, dtype="float32")
    if audio.shape[1] != 2 or not np.isfinite(audio).all():
        raise ValueError(f"expected finite stereo audio: {path}")
    ears = audio.T
    if source_rate != rate:
        ears = np.stack([soxr.resample(np.ascontiguousarray(ear), source_rate, rate, quality="HQ") for ear in ears])
    return np.ascontiguousarray(ears, dtype=np.float32), int(source_rate)


def snapshot(work: Work, repo: str) -> Path:
    """Local Hugging Face snapshot of the pinned revision of ``repo``."""
    path = Path(work.paths()["hf_hub"]) / f"models--{repo.replace('/', '--')}" / "snapshots" / pretrained()[repo]
    if not path.is_dir():
        raise FileNotFoundError(f"missing model snapshot: {path}")
    return path


def transcript_path(work: Work, model: str, source: str) -> Path:
    return work.dir("speech", "transcripts", model) / f"{source}.json"


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def units(work: Work, source: str, dedup: bool = False) -> list[tuple[Path, list[str]]]:
    """(file, signal ids) to decode, in input order. ``dedup``: identical files are decoded once (first occurrence),
    which also decides who shares a batch."""
    found: dict[str, tuple[Path, list[str]]] = {}
    for signal in work.signals():
        path = source_path(work, signal, source)
        key = hashlib.sha256(path.read_bytes()).hexdigest() if dedup else signal.signal_id
        found.setdefault(key, (path, []))[1].append(signal.signal_id)
    return list(found.values())


def interleaved(transcribe: Callable[[list[np.ndarray]], list[dict]]) -> Callable:
    """One model call per batch, waveforms ordered [signal 1 left, signal 1 right, signal 2 left, ...]."""
    def decode(batch: list[np.ndarray]) -> list[tuple[dict, dict]]:
        ears = transcribe([signal[ear] for signal in batch for ear in range(2)])
        if len(ears) != 2 * len(batch):
            raise RuntimeError("wrong number of transcriptions")
        return list(zip(ears[0::2], ears[1::2]))

    return decode


def per_ear(transcribe: Callable[[list[np.ndarray]], list[dict]]) -> Callable:
    """Two model calls per batch: all left ears, then all right ears."""
    def decode(batch: list[np.ndarray]) -> list[tuple[dict, dict]]:
        return list(zip(transcribe([signal[0] for signal in batch]), transcribe([signal[1] for signal in batch]), strict=True))

    return decode


def decode_source(work: Work, model: str, source: str, batch_size: int, decode: Callable, *,
                  dedup: bool = False, rate: int = 16_000) -> None:
    """Write transcripts/<model>/<source>.json. ``decode`` maps a list of (2, samples) arrays to (left, right) pairs;
    ``batch_size`` counts signals."""
    todo = units(work, source, dedup)
    records: dict[str, dict] = {}
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        loaded = [load_ears(path, rate) for path, _ in batch]
        results = decode([ears for ears, _ in loaded])
        for (_, ids), (ears, source_rate), (left, right) in zip(batch, loaded, results, strict=True):
            samples = ears.shape[1]
            for signal_id in ids:
                records[signal_id] = {"source_sample_rate": source_rate, "sample_rate": rate, "samples": int(samples),
                                      "ears": {"left": left, "right": right}}
        print(f"{model} {source}: {min(start + batch_size, len(todo))}/{len(todo)}", flush=True)
    write_json(transcript_path(work, model, source), {s.signal_id: records[s.signal_id] for s in work.signals()})


def special_ids(model, tokenizer) -> set[int]:
    """Token ids that carry no text: tokenizer specials and the model's pad / eos / bos / decoder-start ids."""
    special = {int(value) for value in tokenizer.all_special_ids}
    for config in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        if config is None:
            continue
        for name in ("pad_token_id", "eos_token_id", "bos_token_id", "decoder_start_token_id"):
            value = getattr(config, name, None)
            if value is not None:
                special.update(int(v) for v in (value if isinstance(value, (list, tuple, set)) else [value]))
    return special


def token_scores(model, generated, tokenizer) -> list[tuple[list[str], list[float], list[float]]]:
    """(token texts, log-probabilities, probabilities) of the non-special generated tokens of every row."""
    import torch

    scores = model.compute_transition_scores(
        generated.sequences, generated.scores, beam_indices=getattr(generated, "beam_indices", None),
        normalize_logits=True).float().detach().cpu()
    ids = generated.sequences[:, -scores.shape[1]:].detach().cpu()
    special = special_ids(model, tokenizer)
    rows = []
    for row_ids, row_scores in zip(ids, scores, strict=True):
        texts, logs, probs = [], [], []
        for token_id, logprob in zip(row_ids.tolist(), row_scores.tolist(), strict=True):
            if token_id in special:
                continue
            texts.append(str(tokenizer.convert_ids_to_tokens(int(token_id))))
            logs.append(float(logprob))
            probs.append(float(torch.exp(torch.tensor(logprob)).item()))
        rows.append((texts, logs, probs))
    return rows


def word_confidences(token_texts: list[str], token_confidences: list[float]) -> list[float]:
    """Minimum token probability per whitespace-delimited word."""
    groups: list[list[float]] = []
    current: list[float] = []
    for piece, confidence in zip(token_texts, token_confidences, strict=True):
        if (piece[:1].isspace() or piece.startswith(("Ġ", "▁"))) and current:
            groups.append(current)
            current = []
        if piece.strip().lstrip("Ġ▁"):  # a lone word-boundary marker is not a word
            current.append(float(confidence))
    if current:
        groups.append(current)
    return [float(min(group)) for group in groups]


def scored_ear(text: str, pieces: list[str], logs: list[float], probs: list[float]) -> dict:
    """Ear record of a Transformers decode; the token fields are None when no text token was generated."""
    return {"text": str(text), "token_texts": pieces if logs else None, "token_logprobs": logs if logs else None,
            "token_confidences": probs if logs else None,
            "word_confidences": word_confidences(pieces, probs) if logs else None}
