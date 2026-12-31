"""Parakeet-TDT 0.6b v2 transcriptions (env: nemo, GPU). Greedy TDT, the model stays in fp32, 2 signals per batch.

Writes WORK/speech/transcripts/parakeet_tdt/<source>.json for the four sources (format: ``speech.common``).
Ear fields: text, token_texts, token_logprobs, token_confidences (NeMo max_prob), word_confidences (NeMo, min over
tokens), token_entropy_nats, token_entropy_normalized (each a list, or null).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from shared.workdir import Work, parse_work, pretrained
from speech.common import SOURCES, decode_source, interleaved, transcript_path

REPO_ID = "nvidia/parakeet-tdt-0.6b-v2"
CHECKPOINT = "parakeet-tdt-0.6b-v2.nemo"
# NeMo sometimes fails to aggregate word confidences (decoded and aggregated word counts differ)
AGGREGATION_ERROR = "Something went wrong with word-level confidence aggregation."


def load_parakeet(work: Work):
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import ASRModel
    from omegaconf import open_dict

    checkpoint = hf_hub_download(repo_id=REPO_ID, filename=CHECKPOINT, revision=pretrained()[REPO_ID],
                                 cache_dir=work.paths()["hf_hub"], local_files_only=True)
    model = ASRModel.restore_from(restore_path=checkpoint, map_location="cpu")
    decoding = copy.deepcopy(model.cfg.decoding)
    with open_dict(decoding):
        decoding.strategy = "greedy_batch"
        decoding.preserve_alignments = True
        decoding.compute_timestamps = False
        decoding.compute_hypothesis_token_set = True
        decoding.confidence_cfg = {
            "preserve_frame_confidence": True, "preserve_token_confidence": True, "preserve_word_confidence": True,
            "exclude_blank": True, "aggregation": "min", "tdt_include_duration": False,
            "method_cfg": {"name": "max_prob", "alpha": 1.0, "entropy_type": "gibbs", "entropy_norm": "exp"}}
        decoding.greedy.use_cuda_graph_decoder = False
    model.change_decoding_strategy(decoding, verbose=False)
    model.to("cuda:0")
    model.eval()
    model.requires_grad_(False)
    return model


def _hypotheses(model, waveforms: list[np.ndarray]):
    output = model.transcribe(audio=waveforms, use_lhotse=False, batch_size=len(waveforms), return_hypotheses=True,
                              num_workers=0, verbose=False)
    return output[0] if isinstance(output, tuple) else output


def _set_word_confidence(model, enabled: bool) -> None:
    from omegaconf import open_dict

    decoding = copy.deepcopy(model.cfg.decoding)
    with open_dict(decoding):
        decoding.confidence_cfg.preserve_word_confidence = enabled
    model.change_decoding_strategy(decoding, verbose=False)


def _with_fallback(model, waveforms: list[np.ndarray]) -> list[tuple[object, bool]]:
    """(hypothesis, word confidences usable). After an aggregation error the batch is redone ear by ear, and an ear
    that still fails is decoded without word confidences."""
    try:
        return [(hypothesis, True) for hypothesis in _hypotheses(model, waveforms)]
    except RuntimeError as error:
        if AGGREGATION_ERROR not in str(error):
            raise
    recovered = []
    for waveform in waveforms:
        try:
            recovered.append((_hypotheses(model, [waveform])[0], True))
            continue
        except RuntimeError as error:
            if AGGREGATION_ERROR not in str(error):
                raise
        _set_word_confidence(model, False)
        try:
            recovered.append((_hypotheses(model, [waveform])[0], False))
        finally:
            _set_word_confidence(model, True)
    return recovered


def _token_statistics(model, hypothesis) -> tuple[list[float], list[float], list[float]]:
    """Log-probability, entropy and normalised entropy of every non-blank token, over token + blank logits (the
    duration logits NeMo appends are excluded)."""
    import torch

    blank = int(model.decoding.blank_id)
    durations = len(model.decoding.durations)
    logs, entropies, normalized = [], [], []
    for timestep in hypothesis.alignments or []:
        for distribution, selected in timestep:
            token_id = int(selected.item() if hasattr(selected, "item") else selected)
            if token_id == blank:
                continue
            logits = distribution[:-durations] if durations else distribution
            logp = torch.log_softmax(logits.float(), dim=-1)
            logs.append(float(logp[token_id].item()))
            entropy = float((-(torch.exp(logp) * logp).sum()).item())
            entropies.append(entropy)
            normalized.append(entropy / math.log(max(int(logits.shape[-1]), 2)))
    return logs, entropies, normalized


def _token_texts(model, hypothesis) -> list[str]:
    ids = hypothesis.y_sequence
    ids = ids.detach().cpu().tolist() if hasattr(ids, "detach") else list(ids)
    tokenizer = model.tokenizer
    if hasattr(tokenizer, "ids_to_tokens"):
        return [str(value) for value in tokenizer.ids_to_tokens(ids)]
    return [str(tokenizer.id_to_piece(int(value))) for value in ids]


def transcribe(model, waveforms: list[np.ndarray]) -> list[dict]:
    ears = []
    for hypothesis, words_usable in _with_fallback(model, waveforms):
        confidence = getattr(hypothesis, "token_confidence", None)
        words = getattr(hypothesis, "word_confidence", None) if words_usable else None
        probs = [float(value) for value in confidence] if confidence else None
        pieces = _token_texts(model, hypothesis)
        logs, entropy, normalized = _token_statistics(model, hypothesis)
        if len(pieces) != len(logs) or (probs is not None and len(pieces) != len(probs)):
            raise RuntimeError("token / confidence / alignment lengths differ")
        ears.append({"text": str(hypothesis.text), "token_texts": pieces or None, "token_logprobs": logs or None,
                     "token_confidences": probs, "word_confidences": [float(v) for v in words] if words else None,
                     "token_entropy_nats": entropy or None, "token_entropy_normalized": normalized or None})
    return ears


def main() -> None:
    work = parse_work(__doc__).work
    sources = [s for s in SOURCES if not transcript_path(work, "parakeet_tdt", s).is_file()]
    if not sources:
        return
    model = load_parakeet(work)
    for source in sources:
        decode_source(work, "parakeet_tdt", source, 2, interleaved(lambda waves: transcribe(model, waves)),
                      dedup=source == "audio2_vocals")


if __name__ == "__main__":
    main()
