"""Lexical Difficulty Correction: a ridge regression on the mean training-set difficulty of the lyric words and the severity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import SEVERITIES

PRIOR = 20.0


def correction(weights: str | Path, lexicon: str | Path, prompts: list[str], severity: list[str]) -> np.ndarray:
    """-> Delta_lex [n] in score points; uses the lyrics and the severity only."""
    lex = json.loads(Path(lexicon).read_text(encoding="utf-8"))          # word -> [sum of effects, count]
    w = json.loads(Path(weights).read_text(encoding="utf-8"))
    f = []
    for prompt in prompts:
        v = []
        for word in prompt.split():
            s, n = lex.get(word, (0.0, 0.0))
            v.append(s / (n + PRIOR))
        f.append(float(np.mean(v)) if v else 0.0)
    f = (np.array(f) - w["mu"]) / w["sd"]
    sev = np.array([SEVERITIES.index(s) for s in severity])
    design = np.column_stack([f, f[:, None] * (sev[:, None] == np.arange(3)[None, :]).astype(float)])
    return design @ np.asarray(w["coef"]) + w["intercept"]
