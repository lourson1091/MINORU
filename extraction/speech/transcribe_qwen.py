"""Qwen3-ASR transcriptions (env: qwen3, GPU). bf16, language English, no context (the lyrics are never passed in).

Writes WORK/speech/transcripts/ (format: ``speech.common``):
  qwen3_asr/<source>.json for the four sources, 2 signals per batch. Ear fields: text, token_texts, token_logprobs,
      token_confidences, word_confidences, token_entropy_nats, token_entropy_normalized (lists, or null without tokens).
  qwen3_asr_public/audio1.json: a second decode of Audio1 through the public ``transcribe`` API (4 signals per batch;
      it additionally strips and removes repetitions). Ear fields: text.
"""
from __future__ import annotations

import math

import numpy as np

from shared.workdir import Work, parse_work
from speech.common import (SOURCES, decode_source, interleaved, scored_ear, snapshot, special_ids, token_scores,
                           transcript_path)

REPO_ID = "Qwen/Qwen3-ASR-1.7B"
MAX_NEW_TOKENS = 128
LANGUAGE = "English"


def load_qwen(work: Work):
    import torch
    from qwen_asr import Qwen3ASRModel

    asr = Qwen3ASRModel.from_pretrained(str(snapshot(work, REPO_ID)), dtype=torch.bfloat16, device_map="cuda:0",
                                        max_inference_batch_size=-1, max_new_tokens=MAX_NEW_TOKENS)
    asr.model.eval()
    asr.model.requires_grad_(False)
    return asr


def _entropies(model, generated, tokenizer) -> list[tuple[list[float], list[float]]]:
    """Entropy (nats) and normalised entropy of the softmax at every step that emitted a text token."""
    import torch

    scores = list(generated.scores)
    ids = generated.sequences[:, -len(scores):].detach().cpu()
    special = special_ids(model, tokenizer)
    rows = [([], []) for _ in range(ids.shape[0])]
    for step, logits in enumerate(scores):
        logp = torch.log_softmax(logits.float(), dim=-1)
        entropy = -(torch.exp(logp) * logp).sum(dim=-1).detach().cpu()
        denominator = math.log(max(int(logits.shape[-1]), 2))
        for row, (raw, normalized) in enumerate(rows):
            if int(ids[row, step]) not in special:
                value = float(entropy[row].item())
                raw.append(value)
                normalized.append(value / denominator)
    return rows


def transcribe_scored(asr, waveforms: list[np.ndarray]) -> list[dict]:
    """The steps of the public ``transcribe`` (same prompt and processor) keeping the generation scores."""
    import torch

    prompts = [asr._build_text_prompt(context="", force_language=LANGUAGE) for _ in waveforms]
    inputs = asr.processor(text=prompts, audio=waveforms, return_tensors="pt", padding=True)
    inputs = inputs.to(asr.model.device).to(asr.model.dtype)
    with torch.inference_mode():
        output = asr.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
                                    output_scores=True)
    generated = output.sequences[:, int(inputs["input_ids"].shape[1]):]
    texts = asr.processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    tokenizer = asr.processor.tokenizer
    ears = []
    for text, (pieces, logs, probs), (entropy, normalized) in zip(
            texts, token_scores(asr.model.thinker, output, tokenizer),
            _entropies(asr.model.thinker, output, tokenizer), strict=True):
        if len(pieces) != len(entropy):
            raise RuntimeError("token / entropy lengths differ")
        ears.append({**scored_ear(text, pieces, logs, probs), "token_entropy_nats": entropy or None,
                     "token_entropy_normalized": normalized or None})
    return ears


def transcribe_public(asr, waveforms: list[np.ndarray]) -> list[dict]:
    results = asr.transcribe(audio=[(w, 16_000) for w in waveforms], context=[""] * len(waveforms),
                             language=[LANGUAGE] * len(waveforms), return_time_stamps=False)
    return [{"text": str(result.text)} for result in results]


def main() -> None:
    work = parse_work(__doc__).work
    jobs = [("qwen3_asr", source, 2, transcribe_scored, source == "audio2_vocals") for source in SOURCES]
    jobs.append(("qwen3_asr_public", "audio1", 4, transcribe_public, False))
    jobs = [job for job in jobs if not transcript_path(work, job[0], job[1]).is_file()]
    if not jobs:
        return
    asr = load_qwen(work)
    for model, source, batch_size, transcribe, dedup in jobs:
        decode_source(work, model, source, batch_size, interleaved(lambda waves: transcribe(asr, waves)), dedup=dedup)


if __name__ == "__main__":
    main()
