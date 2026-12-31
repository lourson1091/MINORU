"""Time of every lyric word in the vocal stems: DTW over the Whisper-large-v3 cross-attention of the alignment heads,
with the lyric tokens forced into the decoder (env: main, GPU, bf16, eager attention). Each stem is aligned on its
louder ear. Needs the stems only.

Writes under WORK/speech/:
  alignment/{audio1_vocals,audio2_vocals}.json  {signal_id: {"words": [{word_index, word, token_indices, start_time,
      end_time, duration_seconds, alignment_confidence, alignment_status (ok|low_confidence|failed), failure_reasons}],
      "tokens": [{token_index, token_id, word_index, boundary_time, attention_local_mass}], "qa": {...},
      "audio": {source_sample_rate, source_frames, duration_seconds, selected_ear, left_vocal_rms, right_vocal_rms}}}
  words_vocal1.csv     audio1 vocal stem, rows in input order: signal_id, word_index, word_text, start_time, end_time,
      duration, alignment_confidence, alignment_source, alignment_status, alignment_quality_flags
  words_vocal2.csv.gz  audio2 vocal stem, rows sorted by (signal_id, word_index), floats %.10g: signal_id, word_index,
      start, end, status, object_key, failed
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

from shared.workdir import Work, parse_work, pretrained
from speech.common import snapshot, write_json
from speech.score_lyrics_whisper import PREFIX, REPO_ID, encode_target

RATE = 16_000
FRAME_SECONDS = 0.02
MEDIAN_WIDTH = 7
MIN_ATTENTION_MASS = 0.01
MIN_WORD_SECONDS = 0.04
MAX_WORD_SECONDS = 4.0


def _loud_ear(path: Path) -> tuple[np.ndarray, dict]:
    audio, rate = sf.read(path, always_2d=True, dtype="float32")
    rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2, axis=0))
    ear = int(np.argmax(rms))
    waveform = audio[:, ear]
    if rate != RATE:
        waveform = soxr.resample(waveform, rate, RATE, quality="HQ")
    return np.asarray(waveform, dtype=np.float32), {
        "source_sample_rate": int(rate), "source_frames": int(len(audio)), "duration_seconds": float(len(audio) / rate),
        "selected_ear": ("left", "right")[ear], "left_vocal_rms": float(rms[0]), "right_vocal_rms": float(rms[1])}


class Aligner:
    def __init__(self, work: Work) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        path = snapshot(work, REPO_ID)
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager").to("cuda")
        self.model.eval()
        self.prefix = [int(self.tokenizer.convert_tokens_to_ids(token)) for token in PREFIX]
        self.eos = int(self.model.config.eos_token_id)
        self.heads = [tuple(map(int, pair)) for pair in self.model.generation_config.alignment_heads]

    def _boundaries(self, waveform: np.ndarray, target_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Start time of every token (plus the end of the last) and the attention mass around each start."""
        import torch
        from transformers.models.whisper.generation_whisper import _dynamic_time_warping, _median_filter

        values = self.processor(waveform, sampling_rate=RATE, return_tensors="pt", padding="max_length",
                                truncation=True, return_attention_mask=True)
        decoder = self.prefix + target_ids + [self.eos]
        with torch.inference_mode():
            output = self.model(
                input_features=values["input_features"].to("cuda").to(torch.bfloat16),
                attention_mask=values["attention_mask"].to("cuda"),
                decoder_input_ids=torch.tensor([decoder], dtype=torch.long, device="cuda"),
                output_attentions=True, use_cache=False, return_dict=True)
        # [alignment heads, lyric tokens + eos, encoder frames that cover audio]
        selected = torch.stack([output.cross_attentions[layer][0, head, len(self.prefix):len(decoder), :]
                                for layer, head in self.heads])
        frames = min(selected.shape[-1], max(1, int(math.ceil(len(waveform) / RATE / FRAME_SECONDS))))
        selected = selected[..., :frames].float()
        raw = selected.mean(dim=0)
        std = torch.std(selected, dim=-2, keepdim=True, unbiased=False).clamp_min(1e-6)
        normalized = (selected - torch.mean(selected, dim=-2, keepdim=True)) / std
        normalized = _median_filter(normalized, MEDIAN_WIDTH).mean(dim=0)
        text_indices, time_indices = _dynamic_time_warping(-normalized.cpu().double().numpy())
        jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
        times = time_indices[jumps].astype(float) * FRAME_SECONDS
        if len(times) != len(target_ids) + 1:  # not expected: fall back to the monotonic attention peaks
            times = np.maximum.accumulate(np.argmax(raw.cpu().numpy(), axis=1).astype(float) * FRAME_SECONDS)
        probabilities = raw.clamp_min(0)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mass = []
        for index, moment in enumerate(times[:-1]):
            frame = int(round(moment / FRAME_SECONDS))
            left, right = max(0, frame - 3), min(probabilities.shape[-1], frame + 4)
            mass.append(float(probabilities[index, left:right].sum().item()))
        return times, np.asarray(mass, dtype=float)

    def align(self, stem: Path, prompt: str) -> dict:
        waveform, audio = _loud_ear(stem)
        tokens, words = encode_target(self.tokenizer, prompt)
        ids = [token["token_id"] for token in tokens]
        boundaries, mass = self._boundaries(waveform, ids)
        duration = audio["duration_seconds"]
        boundaries = np.clip(np.maximum.accumulate(boundaries), 0.0, duration)
        for index in range(1, len(boundaries)):  # ties of the 20 ms grid: advance by one frame
            if boundaries[index] <= boundaries[index - 1]:
                boundaries[index] = min(duration, boundaries[index - 1] + FRAME_SECONDS)
        rows, qa = _word_rows(words, tokens, boundaries, mass, duration)
        return {"words": rows,
                "tokens": [{"token_index": i, "token_id": ids[i], "word_index": int(tokens[i]["word_index"]),
                            "boundary_time": float(boundaries[i]), "attention_local_mass": float(mass[i])}
                           for i in range(len(ids))],
                "qa": qa, "audio": audio}


def _word_rows(words: list[str], tokens: list[dict], boundaries: np.ndarray, mass: np.ndarray,
               duration: float) -> tuple[list[dict], dict]:
    rows = []
    for word_index, word in enumerate(words):
        indices = [i for i, token in enumerate(tokens) if token["word_index"] == word_index]
        start = float(boundaries[min(indices)])
        end = float(boundaries[max(indices) + 1])
        length = end - start
        confidence = float(np.mean(mass[indices]))
        reasons = []
        if not (0.0 <= start < end <= duration + 1e-6):
            reasons.append("invalid_or_out_of_range_timestamp")
        if length < MIN_WORD_SECONDS:
            reasons.append("too_short")
        if length > MAX_WORD_SECONDS:
            reasons.append("too_long")
        if confidence < MIN_ATTENTION_MASS:
            reasons.append("low_attention_mass")
        status = "ok" if not reasons else ("low_confidence" if reasons == ["low_attention_mass"] else "failed")
        rows.append({"word_index": word_index, "word": word, "token_indices": indices, "start_time": start,
                     "end_time": end, "duration_seconds": length, "alignment_confidence": confidence,
                     "alignment_status": status, "failure_reasons": reasons})
    starts = np.asarray([row["start_time"] for row in rows], dtype=float)
    ends = np.asarray([row["end_time"] for row in rows], dtype=float)
    overlaps = np.maximum(0.0, ends[:-1] - starts[1:]) if len(rows) > 1 else np.zeros(0)
    order_valid = bool(np.all(np.diff(starts) >= -1e-9) and np.all(np.diff(ends) >= -1e-9))
    count = {status: sum(row["alignment_status"] == status for row in rows)
             for status in ("ok", "low_confidence", "failed")}
    qa = {"words": len(rows), "ok_words": count["ok"], "low_confidence_words": count["low_confidence"],
          "failed_words": count["failed"],
          "valid_word_fraction": float(np.mean([row["alignment_status"] != "failed" for row in rows])),
          "strict_ok_word_fraction": float(np.mean([row["alignment_status"] == "ok" for row in rows])),
          "order_valid": order_valid, "maximum_overlap_seconds": float(np.max(overlaps)) if overlaps.size else 0.0,
          "mean_attention_local_mass": float(np.mean(mass)),
          "sample_status": "ok" if order_valid and not count["failed"] else "failed"}
    return rows, qa


def _object_key(stem: Path, prompt: str, token_ids: list[int]) -> str:
    """The ``object_key`` column of words_vocal2: hash of alignment settings, stem file, lyrics and tokens."""
    identity = {"method": "teacher_forced_whisper_cross_attention_dtw", "model_id": REPO_ID,
                "revision": pretrained()[REPO_ID], "precision": "bf16", "sample_rate": RATE,
                "time_precision_seconds": FRAME_SECONDS, "median_filter_width": MEDIAN_WIDTH,
                "minimum_attention_local_mass": MIN_ATTENTION_MASS, "minimum_word_seconds": MIN_WORD_SECONDS,
                "maximum_word_seconds": MAX_WORD_SECONDS, "maximum_overlap_seconds": 0.001}
    value = {"identity": identity, "vocal2_sha256": hashlib.sha256(stem.read_bytes()).hexdigest(), "prompt": prompt,
             "tokens": token_ids, "source": "vocal2"}
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_csv(path: Path, frame: pd.DataFrame, **options) -> None:
    temporary = path.with_name("tmp_" + path.name)
    frame.to_csv(temporary, index=False, **options)
    temporary.replace(path)


def words_vocal1(work: Work, records: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "signal_id": signal.signal_id, "word_index": word["word_index"], "word_text": word["word"],
        "start_time": word["start_time"], "end_time": word["end_time"], "duration": word["duration_seconds"],
        "alignment_confidence": word["alignment_confidence"],
        "alignment_source": "cached_whisper_large_v3_tf_cross_attention_dtw_vocal1",
        "alignment_status": word["alignment_status"], "alignment_quality_flags": "|".join(word["failure_reasons"]),
    } for signal in work.signals() for word in records[signal.signal_id]["words"]])


def words_vocal2(work: Work, records: dict) -> pd.DataFrame:
    rows = []
    for signal in work.signals():
        record = records[signal.signal_id]
        key = _object_key(work.stem("audio2", signal.signal_id), signal.prompt,
                          [token["token_id"] for token in record["tokens"]])
        rows += [{"signal_id": signal.signal_id, "word_index": word["word_index"], "start": word["start_time"],
                  "end": word["end_time"], "status": word["alignment_status"], "object_key": key,
                  "failed": word["alignment_status"] == "failed"} for word in record["words"]]
    return pd.DataFrame(rows).sort_values(["signal_id", "word_index"], kind="stable")


def main() -> None:
    work = parse_work(__doc__).work
    root = work.dir("speech", "alignment")
    aligner = None
    for source, table, name, options in (
            ("audio1", words_vocal1, "words_vocal1.csv", {}),
            ("audio2", words_vocal2, "words_vocal2.csv.gz", {"float_format": "%.10g", "compression": "gzip"})):
        out = work.dir("speech") / name
        if out.is_file():
            continue
        aligner = aligner or Aligner(work)
        records = {s.signal_id: aligner.align(work.stem(source, s.signal_id), s.prompt) for s in work.signals()}
        write_json(root / f"{source}_vocals.json", records)
        _write_csv(out, table(work, records), **options)
        print(f"aligned {source} vocals: {len(records)} signals", flush=True)


if __name__ == "__main__":
    main()
