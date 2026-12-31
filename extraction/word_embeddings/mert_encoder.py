"""MERT-v2-30s (block 24, fp32): word embeddings of Audio1 (clips of at most 30 s).

Reads  WORK/inputs.json, WORK/speech/words_vocal2.csv.gz
Writes WORK/word_embeddings/word/{emb,flags}_mert_a1.npy     D = 1024 (format: word_pooling)
Environment: moss.
"""
from __future__ import annotations

import torch
from transformers import AutoModel

from shared.workdir import parse_work
from word_embeddings.word_pooling import WordArrays, load_ears, snapshot, uniform_grid

RATE = 24000
BLOCK = 24
DIM = 1024


def main() -> None:
    work = parse_work(__doc__).work
    words = WordArrays(work, "mert_a1", DIM)
    if words.done():
        return
    model = AutoModel.from_pretrained(snapshot(work, "m-a-p/MERT-v2-30s"), trust_remote_code=True, local_files_only=True,
                                      torch_dtype=torch.float32, attn_implementation="sdpa")
    model.eval().to("cuda")
    grid = uniform_grid(0.04)
    for row, signal in enumerate(words.signals):
        ears = []
        for wave in load_ears(signal.audio1, RATE):
            with torch.inference_mode():
                output = model(input_values=torch.from_numpy(wave)[None].to("cuda"), output_hidden_states=True, return_dict=True)
            ears.append(output.hidden_states[BLOCK - 1][0].float().cpu().numpy())
        words.add(row, ears, grid)
        if (row + 1) % 100 == 0 or row + 1 == len(words.signals):
            print(f"mert: {row + 1}/{len(words.signals)}", flush=True)
    words.save()


if __name__ == "__main__":
    main()
