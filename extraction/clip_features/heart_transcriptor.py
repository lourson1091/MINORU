"""HeartTranscriptor-oss (a Whisper fine-tuned on lyrics): free transcription and teacher-forced scores of the lyrics.

Reads   WORK/inputs.json, the Audio1 recordings and WORK/stems/audio2/<id>/vocals.flac
Writes  WORK/clip_features/heart_transcriptor/transcripts.json   {signal_id: [left, right]} of the Audio2 vocal stem
            ear = {text, n_tokens, hit_max, mean_lp, min_lp, mean_ent, eot_lp}   (scores of the model's own transcript)
        WORK/clip_features/heart_transcriptor/lyrics.json
            {signal_id: {text, offsets: [[first, last character] per token], vocal: {lp, ent}, audio1: {lp, ent}}}
            lp / ent: [[left, right] per token, then one row for the end-of-text token]
Environment: heart.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

from shared.workdir import Work, parse_work
from speech.common import write_json
from word_embeddings.word_pooling import load_ears, snapshot

REPO = "HeartMuLa/HeartTranscriptor-oss"
RATE = 16_000
PREFIX = ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")
FILES_PER_GROUP, BATCH = 128, 16                             # recordings per group, ears per batch
MAX_NEW_TOKENS = 256
# the settings of the lyrics transcription example of heartlib; the language is detected by the model
GENERATE = dict(max_new_tokens=MAX_NEW_TOKENS, num_beams=2, task="transcribe", condition_on_prev_tokens=False,
                compression_ratio_threshold=1.8, temperature=(0.0, 0.1, 0.2, 0.4), logprob_threshold=-1.0,
                no_speech_threshold=0.4)


class Transcriptor:
    def __init__(self, path: Path, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(path), torch_dtype=dtype, low_cpu_mem_usage=True).to("cuda").eval().requires_grad_(False)
        self.extractor = WhisperFeatureExtractor.from_pretrained(str(path))
        self.tokenizer = WhisperTokenizerFast.from_pretrained(str(path))
        self.prefix = [self.tokenizer.convert_tokens_to_ids(token) for token in PREFIX]
        self.eot = self.tokenizer.eos_token_id

    def features(self, waves: list[np.ndarray]) -> torch.Tensor:
        return self.extractor(waves, sampling_rate=RATE, return_tensors="pt").input_features.to("cuda", self.dtype)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model.model.encoder(features).last_hidden_state

    def score(self, encoded: torch.Tensor, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-probability and entropy of every text token and of the end-of-text token: (waveforms, tokens + 1)."""
        sequence = torch.tensor([self.prefix + ids + [self.eot]] * len(encoded), device="cuda")
        with torch.inference_mode():
            logits = self.model(encoder_outputs=(encoded,), decoder_input_ids=sequence).logits.float()
            logprob = torch.log_softmax(logits, dim=-1)[:, len(self.prefix) - 1:-1]
            target = sequence[:, len(self.prefix):]
            return logprob.gather(-1, target.unsqueeze(-1)).squeeze(-1), -(logprob.exp() * logprob).sum(-1)

    def transcribe(self, waves: list[np.ndarray], seed: int) -> list[dict]:
        features = self.features(waves)
        torch.manual_seed(seed)                              # the temperature fallback samples
        with torch.inference_mode():
            generated = self.model.generate(features, **GENERATE)
        sequences = generated["sequences"] if isinstance(generated, dict) else generated
        encoded = self.encode(features)
        out = []
        for i, row in enumerate(sequences.cpu().numpy().tolist()):
            ids = [token for token in row if token < self.eot]          # special tokens have larger ids
            ear = {"text": self.tokenizer.decode(ids, skip_special_tokens=True).strip(), "n_tokens": len(ids),
                   "hit_max": len(row) >= MAX_NEW_TOKENS, "mean_lp": None, "min_lp": None, "mean_ent": None, "eot_lp": None}
            if ids:
                logprob, entropy = (x[0] for x in self.score(encoded[i:i + 1], ids))
                ear.update(mean_lp=float(logprob[:-1].mean()), min_lp=float(logprob[:-1].min()),
                           mean_ent=float(entropy[:-1].mean()), eot_lp=float(logprob[-1]))
            out.append(ear)
        return out


def transcribe_vocals(work: Work, model: Transcriptor) -> dict:
    """Recordings are ordered by the hash of the Audio2 file, which decides who shares a batch; copies are decoded once."""
    recordings: dict[str, list] = {}
    for signal in work.signals():
        recordings.setdefault(hashlib.sha256(signal.audio2.read_bytes()).hexdigest(), []).append(signal.signal_id)
    todo = [ids for _, ids in sorted(recordings.items())]
    out = {}
    for first in range(0, len(todo), FILES_PER_GROUP):
        group = todo[first:first + FILES_PER_GROUP]
        waves = [ear for ids in group for ear in load_ears(work.stem("audio2", ids[0]), RATE)]
        ears = []
        for start in range(0, len(waves), BATCH):
            ears += model.transcribe(waves[start:start + BATCH], seed=1234 + start)
        for i, ids in enumerate(group):
            out.update({signal_id: ears[2 * i:2 * i + 2] for signal_id in ids})
        print(f"heart_transcriptor transcripts: {first + len(group)}/{len(todo)}", flush=True)
    return out


def score_lyrics(work: Work, model: Transcriptor) -> dict:
    out = {}
    for signal in work.signals():
        text = signal.prompt.strip()
        text = text[:1].upper() + text[1:]                   # sentence case without a leading space, as the model writes
        encoding = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        record = {"text": text, "offsets": [list(pair) for pair in encoding["offset_mapping"]]}
        for source, path in (("vocal", work.stem("audio2", signal.signal_id)), ("audio1", signal.audio1)):
            scores = model.score(model.encode(model.features(load_ears(path, RATE))), list(encoding["input_ids"]))
            record[source] = {name: x.cpu().numpy().astype(np.float64).T.tolist() for name, x in zip(("lp", "ent"), scores)}
        out[signal.signal_id] = record
    return out


def main() -> None:
    work = parse_work(__doc__).work
    directory = work.dir("clip_features", "heart_transcriptor")
    path = snapshot(work, REPO)
    if not (directory / "transcripts.json").is_file():
        write_json(directory / "transcripts.json", transcribe_vocals(work, Transcriptor(path, torch.float16)))
        torch.cuda.empty_cache()
    if not (directory / "lyrics.json").is_file():
        torch.set_float32_matmul_precision("high")           # TF32, for this part only
        torch.backends.cudnn.allow_tf32 = True
        write_json(directory / "lyrics.json", score_lyrics(work, Transcriptor(path, torch.float32)))


if __name__ == "__main__":
    main()
