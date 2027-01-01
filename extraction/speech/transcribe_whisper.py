"""Whisper free transcriptions (env: main, GPU). bf16, English, greedy, at most 128 new tokens.

Writes WORK/speech/transcripts/ (format: ``speech.common``). The decode settings differ to match the training features: in
bf16 the text depends on the batch composition and on the generation config.
  whisper_{tiny,base,small,medium}/{audio1,audio2_vocals}.json   batches of 16 / 12 / 8 / 4 signals, left ears then
      right ears. Ear fields: text, token_texts, token_logprobs, token_confidences, word_confidences.
  whisper_large_v3/audio1.json         2 signals per batch, both ears in one call. Same ear fields.
  whisper_large_v3/audio2_vocals.json  2 signals per batch, left ears then right ears. Same ear fields.
  whisper_large_v3_batch4/audio1.json              4 signals per batch, the generation config of the model snapshot.
  whisper_large_v3_batch4_unsuppressed/audio1.json the same with a generation config built from config.json only
      (no token suppression list of generation_config.json: music notes appear).
      Ear fields of both: text, token_confidences (probabilities of the non-special tokens; [] if none).
"""
from __future__ import annotations

import copy

import numpy as np

from shared.workdir import Work, parse_work
from speech.common import (decode_source, interleaved, per_ear, scored_ear, snapshot, token_scores,
                           transcript_path)

LARGE = "openai/whisper-large-v3"
SMALLER = {"whisper_tiny": ("openai/whisper-tiny", 16), "whisper_base": ("openai/whisper-base", 12),
           "whisper_small": ("openai/whisper-small", 8), "whisper_medium": ("openai/whisper-medium", 4)}
MAX_NEW_TOKENS = 128


def _english(generation_config, tokenizer):
    """Fields that Transformers needs to accept language / task even without a generation_config.json."""
    config = copy.deepcopy(generation_config)
    config.is_multilingual = True
    config.lang_to_id = {"<|en|>": tokenizer.convert_tokens_to_ids("<|en|>")}
    config.task_to_id = {"transcribe": tokenizer.convert_tokens_to_ids("<|transcribe|>")}
    config.no_timestamps_token_id = tokenizer.convert_tokens_to_ids("<|notimestamps|>")
    config.forced_decoder_ids = None
    return config


def _load(work: Work, repo: str):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    path = snapshot(work, repo)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).to("cuda:0")
    model.eval()
    model.requires_grad_(False)
    return processor, model


def transcribe(processor, model, waveforms: list[np.ndarray]) -> list[dict]:
    import torch

    inputs = processor(waveforms, sampling_rate=16_000, return_tensors="pt", padding=True,
                       return_attention_mask=True).to("cuda:0")
    for key, value in inputs.items():
        if torch.is_tensor(value) and torch.is_floating_point(value):
            inputs[key] = value.to(dtype=model.dtype)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
                                return_dict_in_generate=True, output_scores=True, language="en", task="transcribe")
    texts = processor.batch_decode(output.sequences, skip_special_tokens=True)
    return [scored_ear(text, *scores)
            for text, scores in zip(texts, token_scores(model, output, processor.tokenizer), strict=True)]


def run_size(work: Work, name: str, repo: str, jobs: list[tuple[str, int, callable, bool]]) -> None:
    """jobs: (source, signals per batch, interleaved | per_ear, decode identical files once)."""
    jobs = [job for job in jobs if not transcript_path(work, name, job[0]).is_file()]
    if not jobs:
        return
    processor, model = _load(work, repo)
    model.generation_config = _english(model.generation_config, processor.tokenizer)
    for source, batch_size, ordering, dedup in jobs:
        decode_source(work, name, source, batch_size, ordering(lambda waves: transcribe(processor, model, waves)),
                      dedup=dedup)


def transcribe_batch4(processor, model, generation_config, waveforms: list[np.ndarray]) -> list[dict]:
    import torch

    inputs = processor(waveforms, sampling_rate=16_000, return_tensors="pt", return_attention_mask=True)
    features = inputs.input_features.to("cuda:0", dtype=torch.bfloat16)
    with torch.inference_mode():
        generated = model.generate(features, generation_config=generation_config,
                                   attention_mask=inputs.attention_mask.to("cuda:0"), return_timestamps=False)
    texts = processor.batch_decode(generated.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    scores = model.compute_transition_scores(generated.sequences, generated.scores, normalize_logits=True)
    probs = torch.exp(scores.float()).cpu().numpy()
    ids = generated.sequences[:, -probs.shape[1]:].cpu().numpy()
    special = set(processor.tokenizer.all_special_ids)  # tokenizer specials only, unlike the decodes above
    return [{"text": text, "token_confidences": [float(v) for token, v in zip(row, values) if int(token) not in special]}
            for text, row, values in zip(texts, ids, probs, strict=True)]


def run_batch4(work: Work) -> None:
    names = [n for n in ("whisper_large_v3_batch4", "whisper_large_v3_batch4_unsuppressed")
             if not transcript_path(work, n, "audio1").is_file()]
    if not names:
        return
    from transformers import GenerationConfig

    processor, model = _load(work, LARGE)
    from_snapshot = model.generation_config
    for name in names:
        model.generation_config = (GenerationConfig.from_model_config(model.config) if name.endswith("unsuppressed")
                                   else from_snapshot)
        config = _english(model.generation_config, processor.tokenizer)
        config.language = "en"
        config.task = "transcribe"
        config.num_beams = 1
        config.do_sample = False
        config.max_length = MAX_NEW_TOKENS + 4
        config.max_new_tokens = None
        config.return_dict_in_generate = True
        config.output_scores = True
        decode_source(work, name, "audio1", 4,
                      interleaved(lambda waves: transcribe_batch4(processor, model, config, waves)))


def main() -> None:
    work = parse_work(__doc__).work
    for name, (repo, batch_size) in SMALLER.items():
        run_size(work, name, repo, [("audio1", batch_size, per_ear, False),
                                    ("audio2_vocals", batch_size, per_ear, True)])
    run_size(work, "whisper_large_v3", LARGE, [("audio1", 2, interleaved, False),
                                               ("audio2_vocals", 2, per_ear, True)])
    run_batch4(work)


if __name__ == "__main__":
    main()
