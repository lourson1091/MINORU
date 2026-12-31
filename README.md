# MINORU

**Multi-source Intelligibility Network with Optimized Regression and Unified Scoring for Lyric Intelligibility Prediction**
Minoru Kishi, Shinnosuke Takamichi (Keio University). System of Team T043 for the 2nd Cadenza Lyric Intelligibility Prediction Challenge (CLIP2).

MINORU predicts how intelligible sung lyrics are (0–100) for listeners with hearing loss, from the hearing-loss simulated signal, the unprocessed signal, the lyrics and the hearing-loss severity.

## Status

| part | state |
|---|---|
| prediction from features (all components and weights) | available, checked against the submitted scores |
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
python scripts/download_models.py --prediction-only            # Whisper-small
python -m minoru.predict --features FEATURE_DIR --weights weights --out scores.csv [--device cuda] [--components]
```

The weights (about 3 GB) are not stored in this repository. Put them in `weights/` (download location: to be announced).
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

* **Weights** are trained on the CLIP2 dataset, distributed under [CC BY-NC 4.0](https://zenodo.org/records/24970974): **non-commercial use only**.
* **Word counts** in `extraction/resources/train_word_counts.json` are derived from the lyrics of the CLIP2 training data, so the same CC BY-NC 4.0 terms apply to this file.
* **Pretrained models** are not redistributed here. Each has its own license (`models/pretrained.json`); MuQ and MERT are CC BY-NC 4.0.
* **Code**: license to be decided.

## Citation (dataset and challenge)

```bibtex
@article{roa2027clip2,
  author  = {Roa-Dabike, Gerardo and Cox, Trevor J. and Akeroyd, Michael A. and Bannister, Scott and Fazenda, Bruno and Firth, Jennifer and Graetzer, Simone and Greasley, Alinka and Vos, Rebecca R. and Whitmer, William M. and Barker, Jon P.},
  title   = {{Descriptor: The Second Cadenza Lyric Intelligibility Prediction Dataset (CLIP2)}},
  journal = {IEEE Data Descriptions},
  year    = {2027}
}
@inproceedings{roa2026cadenza_overview,
  author    = {Roa-Dabike, Gerardo and Barker, Jon P. and Cox, Trevor J. and Akeroyd, Michael A. and Bannister, Scott and Fazenda, Bruno and Firth, Jennifer and Graetzer, Simone and Greasley, Alinka and Vos, Rebecca R. and Whitmer, William M.},
  booktitle = {2027 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  title     = {Overview of the Second {C}adenza Lyric Intelligibility Prediction Challenge ({CLIP2})},
  year      = {2027}
}
```
