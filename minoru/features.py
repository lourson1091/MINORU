"""Feature bundle: the interface between feature extraction and prediction (layout: docs/feature_format.md)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# (name, embedding dimension, has a separated-vocal stream). The order is part of the model.
EXTRA_BLOCKS = (("moss", 1280, True), ("qwen", 1024, False), ("muq", 1024, False), ("mert", 1024, False), ("mimo", 1280, False), ("mossaudio", 4096, False))
WHISPER_EMB = ("a1", "v2", "g_a1", "g_v2")
WORD_ARRAYS = (["local", "ctx", "word_hash", "flags_a1", "flags_v2"] + [f"emb_{n}" for n in WHISPER_EMB]
               + [f"{kind}_{n}_{s}" for kind in ("emb", "flags") for n, _, v in EXTRA_BLOCKS for s in (("a1", "v") if v else ("a1",))])
GEMINI_ARRAYS = ("a1", "v", "t", "avail", "sc", "sc_avail")
HEARTCODEC_ARRAYS = ("audio1", "audio1_std", "vocal", "vocal_std", "avail", "sc", "sc_avail")
SEVERITIES = ("No Loss", "Mild", "Moderate")
GEMINI_MODES = ("auto", "on", "off")


class FeatureError(ValueError):
    pass


@dataclass
class FeatureBundle:
    root: Path
    meta: list[dict]                          # one dict per signal: signal_id, prompt, hearing_loss, audio1
    word: dict[str, np.ndarray]
    heartcodec: dict[str, np.ndarray]
    gemini: dict[str, np.ndarray] | None      # None: absent or switched off -> the no-Gemini weights are used
    clip_x: np.ndarray                        # [S, n_columns]
    clip_columns: list[str]
    real: np.ndarray                          # [S, L] bool

    @property
    def ids(self) -> list[str]:
        return [m["signal_id"] for m in self.meta]


def _load_group(root: Path, group: str, names) -> dict[str, np.ndarray]:
    missing = [n for n in names if not (root / group / f"{n}.npy").is_file()]
    if missing:
        raise FeatureError(f"{group}/: missing {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    return {n: np.load(root / group / f"{n}.npy", mmap_mode="r") for n in names}


def load_bundle(root: str | Path, gemini_mode: str = "auto") -> FeatureBundle:
    """gemini_mode: "on" requires gemini/, "off" ignores it, "auto" uses it if it exists."""
    if gemini_mode not in GEMINI_MODES:
        raise ValueError(f"gemini must be one of {GEMINI_MODES}, not {gemini_mode!r}")
    root = Path(root)
    if gemini_mode == "on" and not (root / "gemini").exists():
        raise FeatureError(f"Gemini is on, but {root / 'gemini'} does not exist. Add the Gemini features, or switch Gemini off.")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    n = len(meta)
    if len({m["signal_id"] for m in meta}) != n:
        raise FeatureError("meta.json: duplicated signal_id")
    bad = [m["signal_id"] for m in meta if m["hearing_loss"] not in SEVERITIES or not m["prompt"].split()]
    if bad:
        raise FeatureError(f"meta.json: empty prompt or unknown hearing_loss for {bad[:3]}")
    word = _load_group(root, "word", WORD_ARRAYS)
    heartcodec = _load_group(root, "heartcodec", HEARTCODEC_ARRAYS)
    gemini = None
    if gemini_mode != "off" and (root / "gemini").exists():            # all or nothing: a partial Gemini extraction is an error, not a silent fallback
        gemini = _load_group(root, "gemini", GEMINI_ARRAYS)
        if not np.all(np.asarray(gemini["avail"])):
            raise FeatureError("gemini/: some signals have no Gemini embedding. Finish the extraction, or switch Gemini off (--gemini off) to use the no-Gemini weights.")
    clip_x = np.load(root / "clip" / "X.npy", mmap_mode="r")
    clip_columns = (root / "clip" / "columns.txt").read_text(encoding="utf-8").split("\n")
    clip_columns = [c for c in clip_columns if c]
    length = word["local"].shape[1]
    n_words = np.array([len(m["prompt"].split()) for m in meta])
    if word["local"].shape[0] != n or clip_x.shape != (n, len(clip_columns)) or n_words.max() > length:
        raise FeatureError("feature arrays and meta.json disagree on the number of signals / words / columns")
    real = np.arange(length)[None, :] < n_words[:, None]
    return FeatureBundle(root, meta, word, heartcodec, gemini, clip_x, clip_columns, real)
