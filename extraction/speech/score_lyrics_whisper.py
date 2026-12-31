"""Teacher-forced Whisper-large-v3 pass: how likely are the lyrics given each ear of audio1? (env: main, GPU, bf16)

One decoder batch per signal: left ear, right ear and one second of silence, all fed the same lyric tokens.
Writes WORK/speech/teacher_forced/whisper_large_v3.json:
  {signal_id: {"prompt", "n_words", "audio": {source_sample_rate, samples_16khz, duration_seconds},
     "teacher_forced": {"decoder_prefix_ids": [4 ids],
        "tokens": [{token_index, token_id, token_piece, char_start, char_end, word_index,
                    <c>_logprob, <c>_entropy, <c>_target_minus_top1_logprob, <c>_top1_token_id, <c>_target_is_top1
                    for c in left, right, silence, left_audio_delta_logprob, right_audio_delta_logprob}],
        "words": [per-word aggregates, see ``aggregate_words``]}}}
"""
from __future__ import annotations

import re

import numpy as np

from shared.workdir import Work, parse_work
from speech.common import load_ears, snapshot, write_json

REPO_ID = "openai/whisper-large-v3"
PREFIX = ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")
CONDITIONS = ("left", "right", "silence")
METRICS = ("logprob", "entropy", "target_minus_top1_logprob", "top1_token_id", "target_is_top1")


def encode_target(tokenizer, text: str) -> tuple[list[dict], list[str]]:
    """Lyric tokens (without specials) with the index of the whitespace word each belongs to."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(value) for value in encoded["input_ids"]]
    matches = list(re.finditer(r"\S+", text))
    tokens = []
    pieces = tokenizer.convert_ids_to_tokens(ids)
    for index, (token_id, piece, (start, end)) in enumerate(zip(ids, pieces, encoded["offset_mapping"], strict=True)):
        overlaps = [w for w, m in enumerate(matches) if max(start, m.start()) < min(end, m.end())]
        if len(overlaps) > 1:
            raise ValueError(f"token crosses a word boundary in {text!r}")
        tokens.append({"token_index": index, "token_id": token_id, "token_piece": str(piece), "char_start": int(start),
                       "char_end": int(end), "word_index": overlaps[0] if overlaps else None})
    words = [m.group(0) for m in matches]
    if not tokens or {t["word_index"] for t in tokens} - {None} != set(range(len(words))):
        raise ValueError(f"the tokens do not cover every word of {text!r}")
    return tokens, words


def decoder_windows(total: int, capacity: int, block_size: int = 128) -> list[tuple[int, int, int]]:
    """(score_start, score_end, context_start); lyrics longer than the decoder are scored block by block."""
    if total <= capacity:
        return [(0, total, 0)]
    block = min(block_size, max(1, capacity // 2))
    return [(start, min(total, start + block), max(0, min(total, start + block) - capacity))
            for start in range(0, total, block)]


def aggregate_words(tokens: list[dict], words: list[str], scores: dict) -> list[dict]:
    rows = []
    for word_index, word in enumerate(words):
        indices = [i for i, token in enumerate(tokens) if token["word_index"] == word_index]
        row = {"word_index": word_index, "word": word, "token_count": len(indices)}
        for condition in CONDITIONS:
            logprob, entropy, margin, _, top1 = (np.asarray(scores[condition][m], dtype=float)[indices] for m in METRICS)
            row.update({f"{condition}_logprob_mean": float(np.mean(logprob)),
                        f"{condition}_logprob_min": float(np.min(logprob)),
                        f"{condition}_entropy_mean": float(np.mean(entropy)),
                        f"{condition}_entropy_max": float(np.max(entropy)),
                        f"{condition}_margin_mean": float(np.mean(margin)),
                        f"{condition}_margin_min": float(np.min(margin)),
                        f"{condition}_target_top1_fraction": float(np.mean(top1))})
        for ear in ("left", "right"):
            row[f"{ear}_audio_delta_mean"] = row[f"{ear}_logprob_mean"] - row["silence_logprob_mean"]
            row[f"{ear}_audio_delta_min"] = row[f"{ear}_logprob_min"] - row["silence_logprob_min"]
        better = "right" if row["right_logprob_mean"] > row["left_logprob_mean"] else "left"
        row["better_ear"] = better
        row["better_ear_is_right"] = float(better == "right")
        for suffix in ("logprob_mean", "logprob_min", "entropy_mean", "entropy_max", "margin_mean", "margin_min",
                       "target_top1_fraction", "audio_delta_mean", "audio_delta_min"):
            row[f"better_{suffix}"] = row[f"{better}_{suffix}"]
        for name in ("logprob_mean", "logprob_min", "entropy_mean", "audio_delta_mean"):
            row[f"lr_{name}_absdiff"] = abs(row[f"left_{name}"] - row[f"right_{name}"])
        rows.append(row)
    return rows


class TeacherForcer:
    def __init__(self, work: Work) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        path = snapshot(work, REPO_ID)
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16,
                                                               local_files_only=True).to("cuda:0")
        self.model.eval()
        self.model.requires_grad_(False)
        self.prefix = [int(self.tokenizer.convert_tokens_to_ids(token)) for token in PREFIX]
        self.capacity = int(getattr(self.model.config, "max_target_positions", 448)) - len(self.prefix)
        self.silence = self._encode([np.zeros(16_000, dtype=np.float32)])

    def _encode(self, waveforms: list[np.ndarray]):
        import torch

        values = self.processor(waveforms, sampling_rate=16_000, return_tensors="pt", padding="max_length",
                                truncation=True, return_attention_mask=True)
        with torch.inference_mode():
            return self.model.model.encoder(
                input_features=values["input_features"].to("cuda:0").to(torch.bfloat16),
                attention_mask=values["attention_mask"].to("cuda:0"), return_dict=True).last_hidden_state

    def _score_window(self, hidden, target_ids: list[int], offset: int, count: int) -> dict:
        import torch
        from transformers.modeling_outputs import BaseModelOutput

        decoder = torch.tensor([self.prefix + target_ids] * 3, dtype=torch.long, device="cuda:0")
        with torch.inference_mode():
            output = self.model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden), decoder_input_ids=decoder,
                                use_cache=False, return_dict=True)
        first = len(self.prefix) - 1 + offset
        logits = output.logits[:, first:first + count].float()
        target = torch.tensor(target_ids[offset:offset + count], dtype=torch.long, device="cuda:0")
        logp = torch.log_softmax(logits, dim=-1)
        selected = logp.gather(-1, target.view(1, -1, 1).expand(3, -1, -1)).squeeze(-1)
        top_values, top_ids = logp.max(dim=-1)
        entropy = -(torch.exp(logp) * logp).sum(dim=-1)
        margin = selected - top_values
        return {name: {"logprob": selected[i].cpu().tolist(), "entropy": entropy[i].cpu().tolist(),
                       "target_minus_top1_logprob": margin[i].cpu().tolist(), "top1_token_id": top_ids[i].cpu().tolist(),
                       "target_is_top1": (top_ids[i] == target).to(torch.int).cpu().tolist()}
                for i, name in enumerate(CONDITIONS)}

    def score(self, ears: np.ndarray, text: str) -> dict:
        import torch

        tokens, words = encode_target(self.tokenizer, text)
        ids = [token["token_id"] for token in tokens]
        hidden = torch.cat([self._encode([ears[0], ears[1]]), self.silence], dim=0)
        scores = {c: {m: [] for m in METRICS} for c in CONDITIONS}
        for start, end, context in decoder_windows(len(ids), self.capacity):
            block = self._score_window(hidden, ids[context:end], start - context, end - start)
            for condition in CONDITIONS:
                for metric in METRICS:
                    scores[condition][metric].extend(block[condition][metric])
        for index, token in enumerate(tokens):
            for condition in CONDITIONS:
                for metric in METRICS:
                    token[f"{condition}_{metric}"] = scores[condition][metric][index]
            token["left_audio_delta_logprob"] = token["left_logprob"] - token["silence_logprob"]
            token["right_audio_delta_logprob"] = token["right_logprob"] - token["silence_logprob"]
        return {"decoder_prefix_ids": self.prefix, "tokens": tokens,
                "words": aggregate_words(tokens, words, scores)}


def main() -> None:
    work = parse_work(__doc__).work
    out = work.dir("speech", "teacher_forced") / "whisper_large_v3.json"
    if out.is_file():
        return
    forcer = TeacherForcer(work)
    records = {}
    for count, signal in enumerate(work.signals(), 1):
        ears, source_rate = load_ears(signal.audio1)
        if ears.shape[1] > 30 * 16_000:
            raise ValueError(f"audio longer than the 30 s Whisper window: {signal.audio1}")
        records[signal.signal_id] = {
            "prompt": signal.prompt, "n_words": signal.n_words,
            "audio": {"source_sample_rate": source_rate, "samples_16khz": int(ears.shape[1]),
                      "duration_seconds": float(ears.shape[1] / 16_000.0)},
            "teacher_forced": forcer.score(ears, signal.prompt)}
        if len(records[signal.signal_id]["teacher_forced"]["words"]) != signal.n_words:
            raise ValueError(f"word count of the lyrics differs from n_words: {signal.signal_id}")
        if count % 100 == 0:
            print(f"teacher forced: {count}", flush=True)
    write_json(out, records)


if __name__ == "__main__":
    main()
