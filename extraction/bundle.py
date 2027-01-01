"""Assemble the feature bundle that `python -m minoru.predict` reads (layout: docs/feature_format.md).

Reads  DIR/word_features/word/*.npy, DIR/word_embeddings/{word,heartcodec}/*.npy, DIR/clip_features/*.npz,
       DIR/gemini/{*.npy, clip.npz} if the optional Gemini step is complete
Writes DIR/bundle/{meta.json, word/, heartcodec/, [gemini/,] clip/X.npy, clip/columns.txt}
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from gemini_embeddings import CLIP_COLUMNS as GEMINI_COLUMNS
from shared.workdir import RESOURCES, Work, parse_work, save_array


def clip_table(files: list[Path], columns: list[str], n: int) -> np.ndarray:
    values: dict[str, np.ndarray] = {}
    for path in files:
        with np.load(path) as z:
            names, x = z["names"].astype(str), z["x"]
            if x.shape != (n, len(names)):
                raise ValueError(f"{path.name}: shape {x.shape} does not match {n} signals x {len(names)} columns")
            for i, name in enumerate(names):
                if name in values:
                    raise ValueError(f"column {name} is produced twice")
                values[name] = x[:, i]
    missing = [c for c in columns if c not in values]
    if missing:
        raise ValueError(f"{len(missing)} clip columns were not produced, e.g. {missing[:5]}")
    return np.stack([values[c] for c in columns], axis=1).astype(np.float32)


def main() -> None:
    work: Work = parse_work(__doc__).work
    signals, out = work.signals(), work.dir("bundle")
    gemini = (work.root / "gemini/avail.npy").is_file()
    groups = {"word": ("word_features/word", "word_embeddings/word"), "heartcodec": ("word_embeddings/heartcodec",), **({"gemini": ("gemini",)} if gemini else {})}
    for group, sources in groups.items():
        work.dir("bundle", group)
        for source in sources:
            for path in sorted((work.root / source).glob("*.npy")):
                shutil.copyfile(path, out / group / path.name)
    columns = (RESOURCES / "clip_columns.txt").read_text(encoding="utf-8").split()
    files = sorted((work.root / "clip_features").glob("*.npz"))
    if gemini:
        files.append(work.root / "gemini/clip.npz")
        columns += GEMINI_COLUMNS
    work.dir("bundle", "clip")
    save_array(out / "clip/X.npy", clip_table(files, columns, len(signals)))
    (out / "clip/columns.txt").write_text("\n".join(columns) + "\n")
    meta = [{"signal_id": s.signal_id, "prompt": s.prompt, "hearing_loss": s.hearing_loss, "audio1": str(s.audio1)} for s in signals]
    (out / "meta.json").write_text(json.dumps(meta, indent=0) + "\n")
    print(f"bundle: {len(signals)} signals, {'with' if gemini else 'without'} Gemini -> {out}")


if __name__ == "__main__":
    main()
