"""MuQ-large (Conformer block 11, fp32): word embeddings of Audio1.

Reads  WORK/inputs.json, WORK/speech/words_vocal2.csv.gz
Writes WORK/word_embeddings/word/{emb,flags}_muq_a1.npy     D = 1024 (format: word_pooling)
Environment: ssl, with the site-packages of the main environment on PYTHONPATH.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import sys
import types
from pathlib import Path

import torch

from shared.workdir import parse_work
from word_embeddings.word_pooling import WordArrays, load_ears, snapshot, uniform_grid

RATE = 24000
BLOCK = 11
DIM = 1024


class _Captured(Exception):
    pass


def _muq_class():
    """The ``MuQ`` class of the muq package, without importing the rest of the package (and its extra dependencies)."""
    root = Path(importlib.metadata.distribution("muq").locate_file("muq")).resolve()
    for name, directory in (("muq_only", root), ("muq_only.muq", root / "muq")):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [str(directory)]
    spec = importlib.util.spec_from_file_location("muq_only.muq.muq", root / "muq" / "muq.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.MuQ


def main() -> None:
    work = parse_work(__doc__).work
    words = WordArrays(work, "muq_a1", DIM)
    if words.done():
        return
    model = _muq_class().from_pretrained(snapshot(work, "OpenMuQ/MuQ-large-msd-iter"), local_files_only=True, strict=True)
    model.model.conformer.config._attn_implementation = "eager"         # the attention the package was written for
    # requires_grad off is not only a memory matter here: the frames change slightly without it
    model.to(device="cuda", dtype=torch.float32).eval().requires_grad_(False)
    captured = []

    def capture(_module, _inputs, output):
        captured.append(output[0] if isinstance(output, (tuple, list)) else output)
        raise _Captured

    model.model.conformer.layers[BLOCK - 1].register_forward_hook(capture)
    grid = uniform_grid(0.04)
    for row, signal in enumerate(words.signals):
        values = torch.stack([torch.from_numpy(w) for w in load_ears(signal.audio1, RATE)]).to("cuda", dtype=torch.float32)
        captured.clear()
        with torch.inference_mode():
            try:
                model(values, output_hidden_states=False)
            except _Captured:
                pass
        hidden = captured[0]
        words.add(row, [hidden[ear].float().cpu().numpy() for ear in range(2)], grid)
        if (row + 1) % 100 == 0 or row + 1 == len(words.signals):
            print(f"muq: {row + 1}/{len(words.signals)}", flush=True)
    words.save()


if __name__ == "__main__":
    main()
