"""Beta-Binomial Modeling: 24 statistics of one fold's word probabilities -> sentence score (mean of the Beta-Binomial)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch

from .features import SEVERITIES

FEATURES = ["mean", "std", "min", "max", "median", "q10", "q25", "q75", "q90", "entropy_mean", "entropy_std", "frac_lt_0.2", "frac_lt_0.35", "frac_lt_0.5",
            "frac_gt_0.65", "frac_gt_0.8", "frac_ambig_0.4_0.6", "n_words", "log_n_words", "seed_score_var", "seed_word_var_mean",
            "sev_No Loss", "sev_Mild", "sev_Moderate"]


def feature_matrix(P: np.ndarray, real: np.ndarray, sev: np.ndarray) -> np.ndarray:
    """P [seeds, n, L] (NaN on padding), real [n, L], sev [n] of severity names -> [n, 24]."""
    pm = P.mean(axis=0)
    pr = np.where(real, pm, np.nan)
    N = real.sum(axis=1).astype(float)
    pc = np.clip(pr, 1e-6, 1 - 1e-6)
    ent = -(pc * np.log(pc) + (1 - pc) * np.log1p(-pc)) / np.log(2.0)
    frac = lambda cond: np.nanmean(np.where(real, cond, np.nan), axis=1)  # noqa: E731
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = np.nanquantile(pr, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
        score_s = 100.0 * np.nansum(np.where(real[None], P, 0.0), axis=2) / N[None]
        word_var = np.nanvar(np.where(real[None], P, np.nan), axis=0)
        f = {"mean": np.nanmean(pr, axis=1), "std": np.nanstd(pr, axis=1), "min": np.nanmin(pr, axis=1), "max": np.nanmax(pr, axis=1),
             "median": q[2], "q10": q[0], "q25": q[1], "q75": q[3], "q90": q[4], "entropy_mean": np.nanmean(ent, axis=1), "entropy_std": np.nanstd(ent, axis=1),
             "frac_lt_0.2": frac(pm < 0.2), "frac_lt_0.35": frac(pm < 0.35), "frac_lt_0.5": frac(pm < 0.5), "frac_gt_0.65": frac(pm > 0.65),
             "frac_gt_0.8": frac(pm > 0.8), "frac_ambig_0.4_0.6": frac((pm >= 0.4) & (pm <= 0.6)), "n_words": N, "log_n_words": np.log(N),
             "seed_score_var": score_s.var(axis=0), "seed_word_var_mean": np.nanmean(word_var, axis=1)}
    for s in SEVERITIES:
        f[f"sev_{s}"] = (sev == s).astype(float)
    return np.stack([f[c] for c in FEATURES], axis=1)


def _head_score(z: dict, X: np.ndarray) -> np.ndarray:
    Xz = torch.tensor((X - z["mu"]) / z["sd"], dtype=torch.float32)
    pbar = torch.tensor(np.clip(X[:, 0], 1e-4, 1 - 1e-4), dtype=torch.float32)
    t = lambda k: torch.from_numpy(z[k])  # noqa: E731
    h = torch.nn.functional.gelu(torch.nn.functional.linear(Xz, t("w_0.weight"), t("w_0.bias")))
    o = torch.nn.functional.linear(h, t("w_3.weight"), t("w_3.bias"))
    logit = torch.log(pbar.clamp(1e-4, 1 - 1e-4)) - torch.log1p(-pbar.clamp(1e-4, 1 - 1e-4))
    mu = torch.sigmoid(logit + o[:, 0]).clamp(1e-4, 1 - 1e-4)
    return 100.0 * mu.numpy().astype(np.float64)


def sentence_scores(weights: str | Path, words: np.ndarray, real: np.ndarray, sev: np.ndarray) -> np.ndarray:
    """words [fold, seed, n, L] -> P_word [n]: per fold, the mean of the 3 heads (clipped); then the mean over folds."""
    heads = []
    for path in sorted(Path(weights).glob("head*.npz")):
        with np.load(path, allow_pickle=False) as z:
            heads.append({k: z[k] for k in z.files})
    if not heads:
        raise FileNotFoundError(f"no Beta-Binomial Modeling weights under {weights}")
    cols = [FEATURES.index(str(c)) for c in heads[0]["features"]]
    per_fold = []
    for P in words:
        X = feature_matrix(P, real, sev)[:, cols]
        per_fold.append(np.clip(np.mean([_head_score(h, X) for h in heads], axis=0), 0, 100))
    return np.mean(per_fold, axis=0)
