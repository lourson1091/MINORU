"""Assemble the feature bundle that `python -m minoru.predict` reads (layout: docs/feature_format.md).

Reads  DIR/word_features/word/*.npy, DIR/word_embeddings/{word,heartcodec}/*.npy, DIR/clip_features/*.npz
Writes DIR/bundle/{meta.json, word/, heartcodec/, clip/X.npy, clip/columns.txt}
"""
from __future__ import annotations

import json
import shutil

import numpy as np

from shared.workdir import RESOURCES, Work, parse_work, save_array


def clip_table(work: Work, columns: list[str], n: int) -> np.ndarray:
    values: dict[str, np.ndarray] = {}
    for path in sorted((work.root / "clip_features").glob("*.npz")):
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
    for group, sources in (("word", ("word_features/word", "word_embeddings/word")), ("heartcodec", ("word_embeddings/heartcodec",))):
        work.dir("bundle", group)
        for source in sources:
            for path in sorted((work.root / source).glob("*.npy")):
                shutil.copyfile(path, out / group / path.name)
    columns = (RESOURCES / "clip_columns.txt").read_text(encoding="utf-8").split()
    work.dir("bundle", "clip")
    save_array(out / "clip/X.npy", clip_table(work, columns, len(signals)))
    (out / "clip/columns.txt").write_text("\n".join(columns) + "\n")
    meta = [{"signal_id": s.signal_id, "prompt": s.prompt, "hearing_loss": s.hearing_loss, "audio1": str(s.audio1)} for s in signals]
    (out / "meta.json").write_text(json.dumps(meta, indent=0) + "\n")
    print(f"bundle: {len(signals)} signals -> {out}")


if __name__ == "__main__":
    main()
