# Feature extraction

Computes the feature bundle that `python -m minoru.predict` reads (layout: [docs/feature_format.md](../docs/feature_format.md)) from audio and lyrics.
Gemini features are not produced, so the prediction uses the weights trained without them; it is **not** the submitted system.

## Requirements

* Linux and an NVIDIA GPU with CUDA.
* Six Python 3.11 environments, one per file in [envs/](../envs): `main`, `qwen3`, `nemo`, `moss`, `ssl`, `heart`. `ssl` holds little more than MuQ and takes the other packages from `main`.
* The CMU pronouncing dictionary of pocketsphinx, by default `/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict`
  (Debian / Ubuntu package `pocketsphinx-en-us`). For another location, add `"cmudict": "PATH"` to `paths.json`.
* About 119 GB for the pretrained models. The work directory took about 8 MB per signal.

## Setup

Create each environment with Python 3.11 and install its package list. `main`, `nemo` and `heart` pin CUDA 12.8 builds of PyTorch (`+cu128`),
which are not on PyPI, so these three need the PyTorch index:

```bash
python3.11 -m venv MAIN_VENV
MAIN_VENV/bin/python -m pip install -r envs/main.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

```bash
python scripts/download_models.py                                   # pretrained models
python scripts/fetch_third_party.py --dest third_party --python MAIN_VENV/bin/python --venvs venvs.json
```

`venvs.json` maps the six names to the environment directories: `{"main": "DIR", "qwen3": "DIR", ...}`.
The second command writes `third_party/paths.json`, which `extract.py` needs.

HeartCodec also needs 17 MB of quantizer weights, downloaded once into the model cache. The command reads `WORK/paths.json`:

```bash
mkdir -p WORK && cp third_party/paths.json WORK/
PYTHONPATH=extraction HEART_VENV/bin/python -m word_embeddings.heartcodec_latents --work WORK --fetch-quantizer
```

## Run

```bash
python extraction/extract.py --metadata META.json --signals SIGNALS --unprocessed UNPROCESSED --work WORK --paths third_party/paths.json
python -m minoru.predict --features WORK/bundle --weights weights --out scores.csv --device cuda
```

* `META.json`: a list of `{"signal": ID, "prompt": LYRICS, "hearing_loss": "No Loss" | "Mild" | "Moderate"}`.
* `SIGNALS/<ID>.flac`: hearing-loss simulated signal (Audio1). `UNPROCESSED/<ID>_unproc.flac`: unprocessed signal (Audio2). Both are stereo.
* Missing environments, models or third-party files are reported before the first step.
* If a run stops, the same command resumes it; steps skip outputs that already exist. Use a new `WORK` for different inputs.

## Steps

[pipeline.py](pipeline.py) lists the 42 steps in order with their environments. Each is a module that can be run alone with `--work WORK`;
its docstring states what it reads and writes.

| directory | content |
|---|---|
| `separation/` | vocal and accompaniment stems (Mel-Band RoFormer) |
| `speech/` | transcripts, scores of the lyrics, word alignment (Whisper, Qwen3-ASR, Parakeet, MiMo, MOSS-Audio) |
| `word_embeddings/` | encoder states per word, HeartCodec statistics |
| `word_features/` | scalar features per word and per sentence |
| `clip_features/` | the 18,370 clip-level columns: ASR agreement, encoder means, HeartTranscriptor, separation, masking, degradation, quality |
| `bundle.py` | assembles `WORK/bundle` |
| `shared/`, `resources/` | common code; column names and word counts |

## Reproducibility

The steps were run on 8 signals of the official evaluation set and compared with the original research code on the same machine:

* All word-level and HeartCodec arrays were identical.
* 18,193 of the 18,370 clip columns were identical. 168 of the others are HASPI / HASQI, which add unseeded random noise and also change between
  runs of the original code. The remaining 9 differ by at most 3e-8.
* The final score differed by at most 0.063 points, on one signal, because of the HASPI / HASQI noise.

Compared with the features stored for the submission (without Gemini):

* 38 evaluation signals chosen for extreme input (near-silent, 1.6 s to 15.2 s, fewest and most words) ran through all steps.
  The final score differed by 0.11 points on average and by at most 0.47.
* The differences come mainly from the Whisper and Qwen3-ASR transcripts, which depend on the signals that share a batch (bfloat16).
  On the first 48 evaluation signals, where the batches are the same as in the submission, the transcript features agreed except in the last,
  incomplete batch of the small Whisper models.

So the scores of a subset differ slightly from those of the same signals in a full run. `extract.py` fixes the number of CPU threads to 8, because the
last bits of the mel spectrograms, and through them some encoder outputs, depend on it.

Not checked: a whole evaluation set, another machine or GPU, and environments newly created from `envs/`.

`python -m pytest tests` runs quick checks that need no models or audio (`pytest` is not in `requirements.txt`).
