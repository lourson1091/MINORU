"""Word probabilities of the CLIP1 system Stereo Chorus of Whispers: what 12 Whisper models hear in each ear of Audio1
(env: main, GPU, fp32).

The ``predict_word_probs`` function of that system is used: free transcription, then the probability of each decoded token
averaged per word. One ear per call.

Writes WORK/word_features/clip1/whisper/<model>.json: {signal_id: {"left" | "right": {word: probability}}}
"""
from __future__ import annotations

import gc

from shared.workdir import Work, parse_work
from speech.common import snapshot, write_json
from word_features.sources import EARS, use_clip1_code

SIZES = ("tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large", "large-v2",
         "large-v3", "large-v3-turbo")


def main() -> None:
    work: Work = parse_work(__doc__).work
    out = work.dir("word_features", "clip1", "whisper")
    todo = [size for size in SIZES if not (out / f"{size}.json").is_file()]
    if not todo:
        return
    use_clip1_code(work)
    import torch
    import whisper_inference
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    for size in todo:
        path = snapshot(work, f"openai/whisper-{size}")
        processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.float32,
                                                                local_files_only=True).to("cuda")
        model.eval()
        records = {}
        for signal in work.signals():
            records[signal.signal_id] = {
                ear: whisper_inference.predict_word_probs(model, processor, str(signal.audio1), channel=ear,
                                                          is_english_only=size.endswith(".en"), device="cuda")[0]
                for ear in EARS}
        write_json(out / f"{size}.json", records)
        print(f"clip1 word probabilities: whisper-{size}", flush=True)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
