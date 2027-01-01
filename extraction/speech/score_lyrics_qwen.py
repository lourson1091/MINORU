"""Teacher-forced Qwen3-ASR pass: how likely are the lyrics given each ear of Audio1? (env: qwen3, GPU, bf16)

One forward pass per signal (two rows: left, right); signals are never batched together.
Writes WORK/speech/teacher_forced/qwen3_asr.json:
  {signal_id: {"prompt", "source_sample_rate", "samples_16khz", "prompt_token_count", "target_token_ids",
               "target_token_pieces",
               "ears": {"left" | "right": {"tokens": [{token_index, token_id, token_piece, logprob, entropy,
                                                       target_is_top1, target_is_top5}]}}}}
"""
from __future__ import annotations

import numpy as np

from shared.workdir import Work, parse_work
from speech.common import load_ears, snapshot, write_json
from speech.transcribe_qwen import LANGUAGE, MAX_NEW_TOKENS, REPO_ID


def score(asr, ears: np.ndarray, text: str) -> dict:
    import torch

    model, processor = asr.model.thinker, asr.processor
    tokenizer = processor.tokenizer
    target_ids = [int(value) for value in tokenizer(text, add_special_tokens=False)["input_ids"]]
    prompt = asr._build_text_prompt(context="", force_language=LANGUAGE)
    inputs = processor(text=[prompt, prompt], audio=[ears[0], ears[1]], return_tensors="pt", padding=True)
    inputs = {key: value.to(asr.model.device).to(asr.model.dtype) if value.is_floating_point()
              else value.to(asr.model.device) for key, value in inputs.items()}
    width = int(inputs["input_ids"].shape[1])
    if not bool(inputs["attention_mask"][:, -1].bool().all().item()):
        raise RuntimeError("the prompts must be left-padded")
    prompt_counts = inputs["attention_mask"].sum(dim=1)
    if int(prompt_counts[0]) != int(prompt_counts[1]):
        raise RuntimeError("left and right prompt lengths differ")
    targets = torch.tensor([target_ids, target_ids], dtype=torch.long, device=asr.model.device)
    positions = list(range(width - 1, width - 1 + len(target_ids)))  # logits[i - 1] predict token i
    with torch.inference_mode():
        logits = model(input_ids=torch.cat([inputs["input_ids"], targets], dim=1),
                       attention_mask=torch.cat([inputs["attention_mask"],
                                                 torch.ones_like(targets, dtype=inputs["attention_mask"].dtype)], dim=1),
                       input_features=inputs["input_features"],
                       feature_attention_mask=inputs["feature_attention_mask"],
                       use_cache=False).logits[:, positions, :]
    logp = torch.log_softmax(logits.float(), dim=-1)
    selected = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    entropy = -(torch.exp(logp) * logp).sum(dim=-1)
    top1 = logp.argmax(dim=-1).eq(targets)
    top5 = logp.topk(k=5, dim=-1).indices.eq(targets.unsqueeze(-1)).any(dim=-1)
    pieces = [str(value) for value in tokenizer.convert_ids_to_tokens(target_ids)]
    out = {"prompt_token_count": int(prompt_counts[0]), "target_token_ids": target_ids,
           "target_token_pieces": pieces, "ears": {}}
    for row, ear in enumerate(("left", "right")):
        out["ears"][ear] = {"tokens": [
            {"token_index": i, "token_id": token_id, "token_piece": piece, "logprob": float(selected[row, i].item()),
             "entropy": float(entropy[row, i].item()), "target_is_top1": int(top1[row, i].item()),
             "target_is_top5": int(top5[row, i].item())}
            for i, (token_id, piece) in enumerate(zip(target_ids, pieces, strict=True))]}
    return out


def load_qwen(work: Work):
    import torch
    from qwen_asr import Qwen3ASRModel

    return Qwen3ASRModel.from_pretrained(str(snapshot(work, REPO_ID)), dtype=torch.bfloat16, device_map="cuda:0",
                                         max_inference_batch_size=-1, max_new_tokens=MAX_NEW_TOKENS)


def main() -> None:
    work = parse_work(__doc__).work
    out = work.dir("speech", "teacher_forced") / "qwen3_asr.json"
    if out.is_file():
        return
    asr = load_qwen(work)
    records = {}
    for count, signal in enumerate(work.signals(), 1):
        ears, source_rate = load_ears(signal.audio1)
        records[signal.signal_id] = {"prompt": signal.prompt, "source_sample_rate": source_rate,
                                     "samples_16khz": int(ears.shape[1]), **score(asr, ears, signal.prompt)}
        if count % 100 == 0:
            print(f"teacher forced: {count}", flush=True)
    write_json(out, records)


if __name__ == "__main__":
    main()
