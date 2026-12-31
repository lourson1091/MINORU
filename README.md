# MINORU

**Multi-source Intelligibility Network with Optimized Regression and Unified Scoring for Lyric Intelligibility Prediction**
Minoru Kishi, Shinnosuke Takamichi (Keio University). System of Team T043 for the 2nd Cadenza Lyric Intelligibility Prediction Challenge (CLIP2).

MINORU predicts how intelligible sung lyrics are (0–100) for listeners with hearing loss, from the hearing-loss simulated signal, the unprocessed signal, the lyrics and the hearing-loss severity.

## Status

| part | state |
|---|---|
| prediction from features (all components and weights) | available, checked against the submitted scores |
| trained weights | available on [Hugging Face](https://huggingface.co/lourson1091/MINORU) |
| pretrained-model list and download script | available |
| feature extraction from raw audio (without Gemini) | available in [extraction/](extraction/README.md), checked on small sets of signals |

## Components

```
base  = 0.70 * word-level networks (5 folds x 3 seeds, Beta-Binomial head) + 0.15 * LightGBM + 0.15 * Ridge
final = 0.85 * (base + lexical difficulty correction) + 0.15 * listener-response model (fine-tuned Whisper-small)
```

## Usage

Scoring from stored features:

```bash
pip install -r requirements.txt
python scripts/download_weights.py                            # trained weights (about 3 GB) into weights/
python scripts/download_models.py --prediction-only            # Whisper-small
python -m minoru.predict --features FEATURE_DIR --weights weights --out scores.csv [--device cuda] [--components]
```

The trained weights are not stored in this repository. `download_weights.py` gets them from [lourson1091/MINORU](https://huggingface.co/lourson1091/MINORU)
on Hugging Face at a pinned revision and checks their SHA-256 (`models/weights.sha256`); `--check-only` repeats the check without downloading.
The feature layout is described in [docs/feature_format.md](docs/feature_format.md).

From audio and lyrics, see [extraction/README.md](extraction/README.md) (needs a GPU, six Python environments and about 119 GB of pretrained models).

## With and without Gemini

The submitted system uses `gemini-embedding-2`, a paid Google API. If the feature directory has no `gemini/` folder, a second set of weights trained without it is used
(the prediction is then **not** the submitted system; the mode is printed and written to `<out>.mode`).

Official RMSE from the ablation study of the paper:

| mode | validation | evaluation |
|---|---:|---:|
| with Gemini | 15.368 | 16.185 |
| without Gemini | 15.448 | 16.196 |

(The submitted system itself scored 15.370 / 16.180; the "with Gemini" ablation row refits one small head with the ablation procedure.)

## Reproducibility

Starting from stored features, the package was run on the official validation (2,117) and evaluation (2,189) signals on CPU and compared with the stored values.
Extracting features again from audio does not give bit-identical values for every feature (GPU numerics, and unseeded noise inside HASPI / HASQI). On 8 evaluation signals the final score differed from the score from the stored features by at most 0.06 points.

## Licenses

* **Code**: [MIT](LICENSE), except the word counts below. A few lines of `extraction/speech/transcribe_mimo.py` follow the initialization code of
  [MiMo-V2.5-ASR](https://github.com/XiaomiMiMo/MiMo-V2.5-ASR) (Apache-2.0).
* **Weights**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), **non-commercial use only**. They are trained on the [CLIP2 dataset](https://zenodo.org/records/24970974) (CC BY-NC 4.0);
  the listener-response model is fine-tuned from Whisper-small (Apache-2.0).
* **Word counts** in `extraction/resources/train_word_counts.json` are derived from the lyrics of the CLIP2 training data, so the same CC BY-NC 4.0 terms apply to this file.
* **Pretrained models** are not redistributed here. Each has its own license (`models/pretrained.json`); MuQ and MERT are CC BY-NC 4.0.
* **Third-party code** is downloaded by `scripts/fetch_third_party.py`, not included here; each component keeps its own license.

## Citation

In preparation.
