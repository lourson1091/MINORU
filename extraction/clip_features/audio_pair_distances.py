"""What the accompaniment and the hearing-loss simulation change, in ASR statistics and in encoder space (env: main).

mskdiff__<model>__*   ASR statistic of the audio2 vocal stem minus that of the audio2 mixture
ssl_mask__<model>_*   distances between the clip means of the audio2 vocal stem and of the audio2 mixture
ssl_hl__<model>_*     distances between the clip means of the audio2 mixture and of audio1

Reads  WORK/inputs.json, WORK/clip_features/asr_record_scalars.npz, WORK/clip_features/encoder_means/<model>.npz
       WORK/speech/transcripts/{qwen3_asr,parakeet_tdt}/audio2.json
Writes WORK/clip_features/audio_pair_distances.npz
"""
from __future__ import annotations

import numpy as np

from clip_features.asr_embeddings import MODELS as ENCODERS
from clip_features.asr_encoder_common import means_path
from clip_features.audio_asr_mixture import MODELS, scalar_features
from clip_features.audio_common import group_path, load_columns, model_columns, save_matrix, transcripts
from shared.workdir import Work, parse_work

EPS = 1e-12


def distances(first: np.ndarray, second: np.ndarray) -> dict[str, np.ndarray]:
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    d = a - b
    norm_a, norm_b, norm_d = (np.linalg.norm(x, axis=1) for x in (a, b, d))
    zero_a, zero_b = norm_a <= EPS, norm_b <= EPS
    cosine = np.where(zero_a | zero_b, (zero_a & zero_b).astype(float), (a * b).sum(axis=1) / np.maximum(norm_a * norm_b, EPS))
    return {"cosine_distance": np.clip(1.0 - cosine, 0.0, 2.0), "l2_per_sqrt_dim": norm_d / np.sqrt(a.shape[1]),
            "relative_l2": norm_d / (norm_b + EPS), "log_norm_ratio": np.log(norm_a + EPS) - np.log(norm_b + EPS),
            "mean_signed_diff": d.mean(axis=1), "mean_abs_diff": np.abs(d).mean(axis=1),
            "max_abs_diff": np.abs(d).max(axis=1), "diff_std": d.std(axis=1)}


def masking_differences(work: Work, short: str) -> dict[str, np.ndarray]:
    prefix = f"mskdiff__{short}__"
    statistics = [name.removeprefix(prefix) for name in model_columns(prefix)]
    vocals = load_columns(work, [f"vocal__{short}__{name}" for name in statistics])
    records = transcripts(work, MODELS[short], "audio2")
    rows = [scalar_features(records[s.signal_id], s.prompt, "a2")[0] for s in work.signals()]
    # the two tables name the word accuracy differently
    keys = [f"a2__{name.replace('word_match_rate', 'word_accuracy')}" for name in statistics]
    mixture = np.array([[row[key] for key in keys] for row in rows], dtype=np.float64).astype(np.float32)
    difference = vocals.astype(np.float64) - mixture.astype(np.float64)
    return {prefix + name: difference[:, i] for i, name in enumerate(statistics)}


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_pair_distances").is_file():
        return
    values: dict[str, np.ndarray] = {}
    for short in MODELS:
        values.update(masking_differences(work, short))
    for short, model, _ in ENCODERS:
        with np.load(means_path(work, model)) as means:
            pairs = (("ssl_mask", means["audio2_vocals"], means["audio2"]), ("ssl_hl", means["audio2"], means["audio1"]))
        for prefix, first, second in pairs:
            values.update({f"{prefix}__{short}_{name}": value for name, value in distances(first, second).items()})
    names = model_columns(*(f"mskdiff__{short}__" for short in MODELS), "ssl_mask__", "ssl_hl__")
    save_matrix(work, "audio_pair_distances", names, np.stack([values[name] for name in names], axis=1).astype(np.float32))


if __name__ == "__main__":
    main()
