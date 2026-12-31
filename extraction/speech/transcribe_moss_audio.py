"""MOSS-Audio-8B-Instruct transcriptions (env: moss, GPU). bf16, greedy, one ear per call, at most 160 new tokens.

Writes WORK/speech/transcripts/moss_audio/{audio1,audio2_vocals}.json (format: ``speech.common``). Ear fields: text,
token_texts, token_logprobs, token_confidences, token_entropy_nats, token_entropy_normalized (entropy of the raw
next-token softmax over the whole padded vocabulary), word_confidences (always null).

The model code is the official repository (paths.json ``moss_audio_repo``).
"""
from __future__ import annotations

import math
import sys

import numpy as np

from shared.workdir import Work, parse_work
from speech.common import decode_source, per_ear, snapshot, transcript_path

REPO_ID = "OpenMOSS-Team/MOSS-Audio-8B-Instruct"
PROMPT = "Please transcribe this audio."
MAX_NEW_TOKENS = 160
SOURCES = ("audio1", "audio2_vocals")


class MossAudio:
    def __init__(self, work: Work) -> None:
        import torch

        sys.path.insert(0, str(work.third_party("moss_audio_repo")))
        from src.modeling_moss_audio import MossAudioModel
        from src.processing_moss_audio import MossAudioProcessor

        path = str(snapshot(work, REPO_ID))
        torch.manual_seed(0)
        self.model = MossAudioModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16,
                                                    local_files_only=True)
        self.model.eval().to("cuda:0")
        self.processor = MossAudioProcessor.from_pretrained(path, trust_remote_code=True, enable_time_marker=True,
                                                            local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.sample_rate = int(self.processor.config.mel_sr)
        self.log_vocab = math.log(int(self.model.config.language_config.vocab_size))
        config = self.model.generation_config
        eos = (config.eos_token_id if config.eos_token_id is not None
               else self.model.config.language_config.eos_token_id)
        self.eos = {int(e) for e in (eos if isinstance(eos, (list, tuple)) else [eos])}
        pad = config.pad_token_id if config.pad_token_id is not None else self.tokenizer.pad_token_id
        self.pad = int(pad if pad is not None else 151643)
        self.special = {int(i) for i in self.tokenizer.all_special_ids} | self.eos | {self.pad} | {
            self.processor.audio_token_id, self.processor.audio_start_id, self.processor.audio_end_id}

    def transcribe(self, waveform: np.ndarray) -> dict:
        import torch

        encoded = self.processor(text=PROMPT, audios=[np.ascontiguousarray(waveform, dtype=np.float32)],
                                 return_tensors="pt")
        ids = encoded["input_ids"]
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "audio_data": encoded["audio_data"],
                  "audio_data_seqlens": encoded["audio_data_seqlens"].long().reshape(-1)}
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        inputs["audio_data"] = inputs["audio_data"].to(self.model.dtype)
        inputs["audio_input_mask"] = inputs["input_ids"] == self.processor.audio_token_id
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
                                      use_cache=True, return_dict_in_generate=True, output_logits=True,
                                      pad_token_id=self.pad, eos_token_id=sorted(self.eos))
            generated = out.sequences[:, inputs["input_ids"].shape[1]:]
            logits = torch.stack(list(out.logits), dim=1)  # [1, steps, vocab], before any logits processor
            logp = torch.log_softmax(logits.float(), dim=-1)
            entropy = (-(logp.exp() * logp).sum(-1))[0].cpu()
            chosen = logp.gather(-1, generated[..., None].to(logp.device))[0, :, 0].cpu()
        tokens = generated[0].tolist()
        end = next((i for i, token in enumerate(tokens) if token in self.eos), len(tokens))  # first EOS ends the text
        kept = [i for i in range(end) if tokens[i] not in self.special]
        kept_ids = [tokens[i] for i in kept]
        logs = [float(chosen[i]) for i in kept]
        entropies = [float(entropy[i]) for i in kept]
        return {"text": self.processor.decode(kept_ids, skip_special_tokens=True).strip(),
                "token_texts": [self.tokenizer.decode([token], skip_special_tokens=False) for token in kept_ids],
                "token_logprobs": logs, "token_confidences": [math.exp(value) for value in logs],
                "token_entropy_nats": entropies,
                "token_entropy_normalized": [value / self.log_vocab for value in entropies],
                "word_confidences": None}


def main() -> None:
    work = parse_work(__doc__).work
    sources = [s for s in SOURCES if not transcript_path(work, "moss_audio", s).is_file()]
    if not sources:
        return
    model = MossAudio(work)
    for source in sources:
        decode_source(work, "moss_audio", source, 1, per_ear(lambda waves: [model.transcribe(waves[0])]),
                      rate=model.sample_rate)


if __name__ == "__main__":
    main()
