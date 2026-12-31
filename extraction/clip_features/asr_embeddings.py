"""Raw encoder means as columns (12,800) and the Audio1 / Audio2 distances of the same six encoders (24).

emb_<model>_{audio1,vocal}_l<block>_dim_%04d     vocal = Audio2 vocal stem
dist_<model>_audio1_audio2_{cosine,l2,relative_l2,log_norm_ratio}     Audio1 against the Audio2 mixture

Reads   WORK/clip_features/encoder_means/<model>.npz   (asr_encoder_ssl, asr_encoder_qwen, asr_encoder_parakeet)
Writes  WORK/clip_features/asr_embeddings.npz, asr_distances.npz
Environment: main.
"""
from __future__ import annotations

import numpy as np

from shared.workdir import parse_work
from clip_features.asr_common import save_group, save_rows
from clip_features.asr_encoder_common import means_path

MODELS = (("whisper", "whisper_large_v3", 32), ("wavlm", "wavlm_large", 21), ("mert", "mert_v1_330m", 9),
          ("muq", "muq_large", 11), ("qwen", "qwen3_asr_1_7b", 23), ("parakeet", "parakeet_tdt_0_6b_v2", 20))
EPS = 1e-12


def distances(first: np.ndarray, second: np.ndarray) -> dict[str, np.ndarray]:
    """Row-wise distances in float64; a vector with norm <= EPS counts as zero."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    norm_a, norm_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    delta = np.linalg.norm(a - b, axis=1)
    zero_a, zero_b = norm_a <= EPS, norm_b <= EPS
    similarity = np.einsum("ij,ij->i", a, b) / np.where(zero_a | zero_b, 1.0, norm_a * norm_b)
    cosine = np.where(zero_a & zero_b, 0.0, np.where(zero_a | zero_b, 1.0, 1.0 - similarity))
    return {"cosine": np.clip(cosine, 0.0, 2.0), "l2": delta / np.sqrt(float(a.shape[1])),
            "relative_l2": delta / (norm_b + EPS), "log_norm_ratio": np.log(norm_a + EPS) - np.log(norm_b + EPS)}


def main() -> None:
    work = parse_work(__doc__).work
    means = {model: np.load(means_path(work, model)) for _, model, _ in MODELS}

    names, blocks = [], []
    for source, key in (("audio1", "audio1"), ("vocal", "audio2_vocals")):
        for short, model, layer in MODELS:
            block = means[model][key]
            blocks.append(block)
            names += [f"emb_{short}_{source}_l{layer:02d}_dim_{i:04d}" for i in range(block.shape[1])]
    save_group(work, "asr_embeddings", names, np.concatenate(blocks, axis=1))

    columns = {}
    for short, model, _ in MODELS:
        values = distances(means[model]["audio1"], means[model]["audio2"])
        columns.update({f"dist_{short}_audio1_audio2_{kind}": v for kind, v in values.items()})
    save_rows(work, "asr_distances", [{k: v[i] for k, v in columns.items()} for i in range(len(work.signals()))])


if __name__ == "__main__":
    main()
