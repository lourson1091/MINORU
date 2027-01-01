"""Features -> intelligibility score.

    python -m minoru.predict --features FEATURE_DIR --weights weights --out scores.csv [--device cuda] [--gemini auto|on|off]

--gemini on uses the weights trained with Gemini Embedding 2 (the submitted system), off the weights trained without it.
auto (default) means on if FEATURE_DIR has a gemini/ directory, off otherwise.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import beta, clip_models, lexical, listener, word_model
from .features import GEMINI_MODES, load_bundle

W_WORD, W_LGBM, W_RIDGE = 0.70, 0.15, 0.15
W_LISTENER = 0.15


def clip(x):
    return np.clip(x, 0.0, 100.0)


def predict(features: str | Path, weights: str | Path, device: str = "cpu", base_model: str = listener.BASE_MODEL,
            gemini: str = "auto") -> dict:
    fb = load_bundle(features, gemini)
    weights = Path(weights)
    mode = "gemini" if fb.gemini is not None else "no_gemini"
    sev = [m["hearing_loss"] for m in fb.meta]
    prompts = [m["prompt"] for m in fb.meta]
    audio = [str((fb.root / m["audio1"]).resolve()) for m in fb.meta]

    words = word_model.predict_words(weights / "word" / mode, fb, fb.gemini is not None, device)
    p_word = beta.sentence_scores(weights / "beta" / mode, words, fb.real, np.array(sev))
    p_lgbm, p_ridge = clip_models.predict(weights / "clip" / mode, fb)
    d_lex = lexical.correction(weights / "lexical" / f"{mode}.json", weights / "lexical" / "lexicon.json", prompts, sev)
    p_listener = listener.predict(weights / "listener", audio, prompts, sev, device, base_model)

    base = clip(W_WORD * p_word + W_LGBM * p_lgbm + W_RIDGE * p_ridge)
    final = clip((1 - W_LISTENER) * clip(base + d_lex) + W_LISTENER * p_listener)
    return {"mode": mode, "signal_id": fb.ids, "intelligibility_score": final, "word": p_word, "lgbm": p_lgbm, "ridge": p_ridge,
            "base": base, "lexical": d_lex, "listener": p_listener, "word_probabilities": words}


def write_csv(path: str | Path, result: dict, components: bool = False) -> None:
    extra = ["word", "lgbm", "ridge", "base", "lexical", "listener"] if components else []
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["signal_id", "intelligibility_score", *extra])
        for i, sid in enumerate(result["signal_id"]):
            w.writerow([sid, f"{result['intelligibility_score'][i]:.10f}", *[f"{result[k][i]:.10f}" for k in extra]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gemini", choices=GEMINI_MODES, default="auto", help="on: with Gemini features; off: without; auto: on if gemini/ exists (default)")
    ap.add_argument("--whisper-small", default=listener.BASE_MODEL, help="HF id or local directory of openai/whisper-small")
    ap.add_argument("--components", action="store_true", help="also write the component scores")
    a = ap.parse_args()
    result = predict(a.features, a.weights, a.device, a.whisper_small, a.gemini)
    note = "with Gemini features" if result["mode"] == "gemini" else "WITHOUT Gemini features: using the no-Gemini weights, not the submitted system"
    print(f"mode: {result['mode']} -- {note}")
    write_csv(a.out, result, a.components)
    Path(str(a.out) + ".mode").write_text(result["mode"] + "\n")
    print(f"wrote {len(result['signal_id'])} rows to {a.out}")


if __name__ == "__main__":
    main()
