"""ASR of the separated vocals (Audio1 vocals = "a1sep", Audio2 vocals = "a2sep") next to the ASR of the mixtures (env: main).

Reads  WORK/inputs.json
       WORK/speech/transcripts/{qwen3_asr,parakeet_tdt}/{audio1,audio2,audio1_vocals,audio2_vocals}.json
       WORK/clip_features/hidden/{qwen3_asr,parakeet_tdt}.npz   (audio_hidden_qwen, audio_hidden_parakeet)
Writes WORK/clip_features/audio_asr_separated.npz   columns sep_a2sep_qwen::, sep_a2sep_parakeet::, sep_a1_a2_delta::,
       sep_asr_diagnostics::, and mskdiff__ / mskabs__ <model>_<ear>_<statistic> (separated minus mixture Audio2)
"""
from __future__ import annotations

import math

import numpy as np

from clip_features.audio_common import (EARS, group_path, model_columns, save_group, text_agreement, transcripts)
from shared.workdir import parse_work

MODELS = {"qwen": "qwen3_asr", "parakeet": "parakeet_tdt"}
DIAGNOSTICS = {"wer": "reference_wer", "cer": "reference_cer", "token_conf_mean": "token_conf__mean",
               "entropy_nats_mean": "entropy_nats__mean", "entropy_normalized_mean": "entropy_normalized__mean"}


def agreement(reference: object, hypothesis: object) -> dict[str, float]:
    a = text_agreement(reference, hypothesis)
    a["word_match_rate"] = a["word_accuracy"]
    return {k: a[k] for k in ("wer", "cer", "word_match_rate", "hyp_words", "hyp_chars", "insertion", "deletion",
                              "substitution", "word_edit_distance", "char_edit_distance", "token_jaccard", "exact")}


def _sequence_statistics(values: list[float] | None, prefix: str) -> dict[str, float]:
    out = {f"{prefix}__available": float(bool(values))}
    names = ("mean", "variance", "minimum", "p10", "p25", "median", "maximum")
    if not values:
        out.update({f"{prefix}__{name}": math.nan for name in names})
        return out
    a = np.asarray(values, dtype=float)
    out.update({f"{prefix}__mean": float(a.mean()), f"{prefix}__variance": float(a.var()),
                f"{prefix}__minimum": float(a.min()), f"{prefix}__p10": float(np.quantile(a, 0.10)),
                f"{prefix}__p25": float(np.quantile(a, 0.25)), f"{prefix}__median": float(np.median(a)),
                f"{prefix}__maximum": float(a.max())})
    return out


def asr_features(record: dict, reference: str, prefix: str) -> tuple[dict[str, float], dict[str, str]]:
    out: dict[str, float] = {}
    text: dict[str, str] = {}
    for ear in EARS:
        item = record["ears"][ear]
        text[ear] = str(item["text"])
        root = f"{prefix}__{ear}"
        for name, value in agreement(reference, text[ear]).items():
            out[f"{root}__reference_{name}"] = value
        out.update(_sequence_statistics(item.get("token_confidences"), f"{root}__token_conf"))
        out.update(_sequence_statistics(item.get("word_confidences"), f"{root}__word_conf"))
        out.update(_sequence_statistics(item.get("token_logprobs"), f"{root}__token_logprob"))
        out.update(_sequence_statistics(item.get("token_entropy_nats"), f"{root}__entropy_nats"))
        out.update(_sequence_statistics(item.get("token_entropy_normalized"), f"{root}__entropy_normalized"))
    return out, text


def vocal_delta(a1: dict, a2: dict, a1_text: dict, a2_text: dict, short: str) -> dict[str, float]:
    """Audio1 vocals minus Audio2 vocals, and the agreement of their transcripts."""
    out: dict[str, float] = {}
    for ear in EARS:
        root1, root2 = f"a1sep_{short}__{ear}__", f"a2sep_{short}__{ear}__"
        for name in a1:
            suffix = name.removeprefix(root1)
            if not name.startswith(root1) or suffix.endswith("__available"):
                continue
            left, right = a1[name], a2[root2 + suffix]
            out[f"a1_minus_a2_sep_{short}__{ear}__{suffix}"] = (
                float(left - right) if math.isfinite(left) and math.isfinite(right) else math.nan)
        for name, value in agreement(a1_text[ear], a2_text[ear]).items():
            out[f"a1_vs_a2_sep_{short}__{ear}__transcript_{name}"] = value
    return out


def hidden_delta(vocal1: np.ndarray, vocal2: np.ndarray, short: str) -> dict[str, float]:
    """Distances of the pooled encoder states ((2 ears, dim) float32) of the vocals of Audio1 and Audio2."""
    out: dict[str, float] = {}
    for index, ear in enumerate(EARS):
        delta = vocal1[index] - vocal2[index]
        norm = float(np.linalg.norm(vocal1[index]) * np.linalg.norm(vocal2[index]))
        root = f"a1_minus_a2_sep_{short}__{ear}__hidden"
        out[f"{root}_l2"] = float(np.linalg.norm(delta))
        out[f"{root}_mean_abs"] = float(np.mean(np.abs(delta)))
        out[f"{root}_cosine"] = float(np.dot(vocal1[index], vocal2[index]) / norm) if norm else 0.0
    return out


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_asr_separated").is_file():
        return
    sources = ("audio1", "audio2", "audio1_vocals", "audio2_vocals")
    raw = {(short, source): transcripts(work, model, source) for short, model in MODELS.items() for source in sources}
    hidden = {short: np.load(work.root / "clip_features" / "hidden" / f"{model}.npz") for short, model in MODELS.items()}
    hidden = {short: (data["vocal1"].astype(np.float32), data["vocal2"].astype(np.float32))
              for short, data in hidden.items()}
    columns = model_columns("sep_a2sep_qwen::", "sep_a2sep_parakeet::", "sep_a1_a2_delta::", "sep_asr_diagnostics::")
    mask_columns = [c for c in model_columns("mskdiff__", "mskabs__") if c.count("__") == 1]
    rows = []
    for row, signal in enumerate(work.signals()):
        sid, reference = signal.signal_id, signal.prompt
        values: dict[str, float] = {}
        for short in MODELS:
            a1sep, a1_text = asr_features(raw[short, "audio1_vocals"][sid], reference, f"a1sep_{short}")
            a2sep, a2_text = asr_features(raw[short, "audio2_vocals"][sid], reference, f"a2sep_{short}")
            a1mix, _ = asr_features(raw[short, "audio1"][sid], reference, f"a1mix_{short}")
            a2mix, _ = asr_features(raw[short, "audio2"][sid], reference, f"a2mix_{short}")
            values.update({f"sep_a2sep_{short}::{k}": v for k, v in a2sep.items()})
            delta = vocal_delta(a1sep, a2sep, a1_text, a2_text, short)
            delta.update(hidden_delta(hidden[short][0][row], hidden[short][1][row], short))
            values.update({f"sep_a1_a2_delta::{k}": v for k, v in delta.items()})
            for source, table in (("a1mix", a1mix), ("a1sep", a1sep), ("a2sep", a2sep)):
                for ear in EARS:
                    for label, suffix in DIAGNOSTICS.items():
                        values[f"sep_asr_diagnostics::{source}_{short}_{ear}_{label}"] = table[f"{source}_{short}__{ear}__{suffix}"]
            for ear in EARS:
                for label, suffix in DIAGNOSTICS.items():
                    # both sides are float32 table columns before the subtraction
                    diff = float(np.float64(np.float32(a2sep[f"a2sep_{short}__{ear}__{suffix}"]))
                                 - np.float64(np.float32(a2mix[f"a2mix_{short}__{ear}__{suffix}"])))
                    values[f"mskdiff__{short}_{ear}_{label}"] = diff
                    values[f"mskabs__{short}_{ear}_{label}"] = abs(diff)
        rows.append(values)
    save_group(work, "audio_asr_separated", columns + mask_columns, rows)


if __name__ == "__main__":
    main()
