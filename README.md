# MINORU

**MINORU: Multi-source Intelligibility Network with Optimized Regression and Unified Scoring for Lyric Intelligibility Prediction**
[[Weights]](https://huggingface.co/lourson1091/MINORU) [[CLIP2 Challenge]](https://cadenzachallenge.org/docs/clip2/intro)

![Overview of MINORU](docs/overview.png)

---

MINORU predicts how intelligible the lyrics of a song are for listeners with hearing loss, as a score from 0 to 100.
It is the system of Team T043 for the 2nd Cadenza Lyric Intelligibility Prediction Challenge (CLIP2).

This repository contains the code for feature extraction and inference. Training code is not included.

**Inputs**

| input | content |
|---|---|
| Audio1 | the signal after hearing-loss simulation |
| Audio2 | the unprocessed signal; the vocals are separated from it |
| Lyrics | the correct words |
| Severity | `No Loss`, `Mild` or `Moderate` |

Both audio signals must be stereo, sampled at 44.1 kHz and no longer than 30 seconds. The listener-response model uses only the first 12 seconds of Audio1.

**How it works**

1. **Word-level branch**: neural networks estimate the probability that each word is recognized, and Beta-Binomial Modeling turns these into a sentence score.
2. **Clip-level branch**: LightGBM and Ridge predict the score from features of the whole clip.
3. **Listener branch**: Whisper-small, fine-tuned on what listeners typed, imitates their responses.
4. **Fusion**: the three branches are combined, with a correction for the difficulty of the words.

```
base  = 0.70 * word-level + 0.15 * LightGBM + 0.15 * Ridge
score = 0.85 * (base + lexical difficulty correction) + 0.15 * listener-response model
```

## Results

Scores on the official validation and evaluation sets:

| system | validation RMSE ↓ | validation correlation ↑ | evaluation RMSE ↓ | evaluation correlation ↑ |
|---|---:|---:|---:|---:|
| MINORU (submitted system, with Gemini) | 15.370 | 0.8752 | 16.180 | 0.8458 |
| MINORU without Gemini | 15.448 | 0.8737 | 16.196 | 0.8455 |

The weights of both systems are available.

Model, training and inference settings: [Hyperparameters and Experimental Settings](docs/HYPERPARAMETERS.md).

---

## Install

Python 3.11 is required. Prediction runs on a CPU or a GPU.

```bash
git clone https://github.com/lourson1091/MINORU.git
cd MINORU
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

### Pretrained weight files

```bash
python scripts/download_weights.py                    # MINORU weights (about 3 GB), saved in weights/
python scripts/download_models.py --prediction-only   # Whisper-small (about 1 GB)
```

`download_weights.py` also checks the SHA-256 of every file.

---

## Usage

MINORU works in two stages: **audio and lyrics → features → score**.

### 1. Prepare the features

Feature files are not distributed. Compute them from audio and lyrics by following [extraction/README.md](extraction/README.md).
This stage is much heavier than prediction: it needs an NVIDIA GPU, six Python environments and about 160 GB of disk, plus about 8 MB per signal.

If you already have features, arrange them as described in [docs/feature_format.md](docs/feature_format.md).

### 2. Predict the scores

```bash
python -m minoru.predict --features FEATURE_DIR --out scores.csv --device cuda
```

- `--features`: directory of the features (required)
- `--out`: output CSV with the columns `signal_id` and `intelligibility_score` (required)
- `--weights`: directory of the MINORU weights (default: `weights`)
- `--device`: `cpu` or `cuda` (default: `cpu`)
- `--gemini`: `on`, `off` or `auto` (default: `auto`), see [below](#with-and-without-gemini)
- `--components`: also write the score of each component

From Python:

```python
from minoru.predict import predict

result = predict("FEATURE_DIR", "weights", device="cuda")
for signal_id, score in zip(result["signal_id"], result["intelligibility_score"]):
    print(signal_id, score)
```

### With and without Gemini

The submitted system uses `gemini-embedding-2`, a paid Google API. A second set of weights, trained without it, needs no API.
The scores are then not those of the submitted system, but the accuracy is close (see [Results](#results)).

**Features**: Gemini features are computed only if you run the extraction with `--gemini on`. This needs an API key;
see [extraction/README.md](extraction/README.md#gemini-features-optional).

**Prediction**: choose with `--gemini` (in Python, `predict(..., gemini="on")`):

| option | behavior |
|---|---|
| `--gemini on` | use the Gemini features; stops with an error if `gemini/` is missing |
| `--gemini off` | do not use them, even if `gemini/` exists |
| `--gemini auto` (default) | `on` if `gemini/` exists, `off` otherwise |

The matching weights are selected automatically, and the mode is printed and written to `<out>.mode`.

---

## License

**The code is MIT, but the trained weights are for non-commercial use only.**

| item | license |
|---|---|
| Code | [MIT](LICENSE), except the two items below |
| One function in `extraction/speech/transcribe_mimo.py` | [Apache-2.0](licenses/MiMo-V2.5-ASR.txt), adapted from [MiMo-V2.5-ASR](https://github.com/XiaomiMiMo/MiMo-V2.5-ASR) (Copyright 2025 Xiaomi Corporation) |
| `extraction/resources/train_word_counts.json` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), derived from the CLIP2 training lyrics |
| MINORU weights | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), trained on the CLIP2 dataset (CC BY-NC 4.0); the listener-response model is fine-tuned from Whisper-small (Apache-2.0) |

Pretrained models and third-party code are downloaded separately and keep their own licenses (models: [models/pretrained.json](models/pretrained.json)).
Some are restrictive: MuQ and MERT are CC BY-NC 4.0, the NISQA weights are CC BY-NC-SA 4.0, and WavLM is [CC BY-SA 3.0](https://github.com/microsoft/UniSpeech/blob/main/LICENSE).

## Citation

The paper is in preparation.

## Contributors

- Minoru Kishi (Keio University, Japan)
- [Shinnosuke Takamichi](https://sites.google.com/site/shinnosuketakamichi/home) (Keio University, Japan)
