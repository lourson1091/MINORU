"""Word features from the scores of the CLIP1 system Stereo Chorus of Whispers: probabilities per word and quality per signal.

Reads WORK/word_features/clip1/ (written by ``clip1_word_probs`` and ``clip1_quality``).
"""
from __future__ import annotations

import pandas as pd

from shared.workdir import Signal, Work
from word_features.clip1_word_probs import SIZES
from word_features.sources import EARS, csv_round_trip, read_json

QUALITY = ("stoi", "estoi", "pesq", "dns_sig", "dns_bak", "dns_ovrl")
THRESHOLD = 0.5


def clip1_table(work: Work, signals: list[Signal]) -> pd.DataFrame:
    """One row per word, in signal and word order."""
    root = work.root / "word_features" / "clip1"
    probabilities = {size: read_json(root / "whisper" / f"{size}.json") for size in SIZES}
    quality = read_json(root / "quality.json")
    raw = []
    for signal in signals:
        for word in signal.words:
            # that system drops "*" and "," from the lyrics and looks the lower-cased word up
            key = word.replace("*", "").replace(",", "").replace("’", "'").lower()
            row = {}
            for ear in EARS:
                for size in SIZES:
                    row[f"p_{ear}_{size}"] = float(probabilities[size][signal.signal_id][ear].get(key, 0.0))
                for name in QUALITY:
                    value = quality[signal.signal_id][ear][name]
                    row[f"q_{ear}_{name}"] = float("nan") if value is None else value
            raw.append(row)
    raw = csv_round_trip(pd.DataFrame(raw))

    out = {}
    for ear in EARS:
        for size in SIZES:
            out[f"clip1_spelling_posterior_{ear}_{size}"] = raw[f"p_{ear}_{size}"]
        for name in QUALITY:
            out[f"clip1_acoustic_{ear}_{name}"] = raw[f"q_{ear}_{name}"]
    for kind, key, names in (("spelling_posterior", "p", SIZES), ("acoustic", "q", QUALITY)):
        for name in names:
            pair = raw[[f"{key}_left_{name}", f"{key}_right_{name}"]]
            out[f"clip1_{kind}_mean_{name}"] = pair.mean(axis=1)
            out[f"clip1_{kind}_max_{name}"] = pair.max(axis=1)
            out[f"clip1_{kind}_min_{name}"] = pair.min(axis=1)
            out[f"clip1_{kind}_absdiff_{name}"] = (pair.iloc[:, 0] - pair.iloc[:, 1]).abs()
    for ear in EARS:
        values = raw[[f"p_{ear}_{size}" for size in SIZES]]
        root_name = f"clip1_spelling_posterior_{ear}_model"
        out[f"{root_name}_mean"] = values.mean(axis=1)
        out[f"{root_name}_std"] = values.std(axis=1)
        out[f"{root_name}_min"] = values.min(axis=1)
        out[f"{root_name}_max"] = values.max(axis=1)
        out[f"{root_name}_agreement"] = (values >= THRESHOLD).mean(axis=1)
    out["clip1_spelling_posterior_lr_model_agreement_absdiff"] = (
        out["clip1_spelling_posterior_left_model_agreement"]
        - out["clip1_spelling_posterior_right_model_agreement"]).abs()
    return pd.DataFrame(out)
