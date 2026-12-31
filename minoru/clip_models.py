"""LightGBM and Ridge on the clip-level feature matrix (5 folds each, clipped fold predictions averaged)."""
from __future__ import annotations

from pathlib import Path

import lightgbm
import numpy as np

from .features import FeatureBundle, FeatureError

FOLDS = 5


def _matrix(weights: Path, fb: FeatureBundle) -> np.ndarray:
    wanted = [c for c in (weights / "columns.txt").read_text(encoding="utf-8").split("\n") if c]
    pos = {c: i for i, c in enumerate(fb.clip_columns)}
    missing = [c for c in wanted if c not in pos]
    if missing:
        raise FeatureError(f"clip/: {len(missing)} columns missing, e.g. {missing[:3]}")
    return np.asarray(fb.clip_x)[:, [pos[c] for c in wanted]]


def predict(weights: str | Path, fb: FeatureBundle) -> tuple[np.ndarray, np.ndarray]:
    """-> (P_lgbm [n], P_ridge [n])."""
    weights = Path(weights)
    X = _matrix(weights, fb)
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    X64 = np.asarray(X, dtype=np.float64)
    lgbm, ridge = [], []
    for k in range(FOLDS):
        booster = lightgbm.Booster(model_file=str(weights / f"lgbm_fold{k}.txt"))
        lgbm.append(np.clip(booster.predict(X32), 0, 100))
        with np.load(weights / f"ridge_fold{k}.npz", allow_pickle=False) as z:
            filled = np.where(np.isnan(X64), z["fill"][None, :], X64)
            std = ((filled - z["mean"]) / z["scale"]) * z["colw"].astype(np.float64)
            ridge.append(np.clip(std @ z["coef"] + float(z["intercept"]), 0, 100))
    return np.mean(lgbm, axis=0), np.mean(ridge, axis=0)
