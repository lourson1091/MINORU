# Feature extraction

Computes the feature bundle that `python -m minoru.predict` reads (layout: [docs/feature_format.md](../docs/feature_format.md)) from audio and lyrics.
By default, Gemini features are not computed and the prediction uses the weights trained without them; this is **not** the submitted system.
To add them, see [Gemini features](#gemini-features-optional).

## Requirements

* Linux and an NVIDIA GPU with CUDA. Tested on an NVIDIA RTX A6000 (48 GB).
* Six Python 3.11 environments, one per file in [envs/](../envs): `main`, `qwen3`, `nemo`, `moss`, `ssl`, `heart`. `ssl` holds little more than MuQ and takes the other packages from `main`.
* The CMU pronouncing dictionary of pocketsphinx, by default `/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict`
  (Debian / Ubuntu package `pocketsphinx-en-us`). For another location, add `"cmudict": "PATH"` to `paths.json`.

## Setup

Create each environment with Python 3.11 and install its package list. The lists are complete, so use `--no-deps`; without it, pip adds packages that the
steps do not need (in `ssl`, a second PyTorch). `main`, `nemo` and `heart` pin CUDA 12.8 builds of PyTorch (`+cu128`), which are not on PyPI and need the extra index:

```bash
python3.11 -m venv MAIN_VENV
MAIN_VENV/bin/python -m pip install --no-deps -r envs/main.txt --extra-index-url https://download.pytorch.org/whl/cu128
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

* For the CLIP2 dataset, `META.json` is one of its metadata files (for example `metadata/eval_metadata.json`), `SIGNALS` is `eval/signals` and `UNPROCESSED` is `eval/unprocessed`.
* `META.json`: a list of `{"signal": ID, "prompt": LYRICS, "hearing_loss": "No Loss" | "Mild" | "Moderate"}`.
* `SIGNALS/<ID>.flac`: hearing-loss simulated signal (Audio1). `UNPROCESSED/<ID>_unproc.flac`: unprocessed signal (Audio2).
  Both must be stereo, sampled at 44.1 kHz and no longer than 30 seconds.
* Missing environments, models or third-party files are reported before the first step.
* If a run stops, the same command resumes it; steps skip outputs that already exist. Use a new `WORK` for different inputs.

## Gemini features (optional)

The submitted system also uses embeddings from `gemini-embedding-2`, a paid Google API. Add `--gemini on` to compute them:

```bash
export GEMINI_API_KEY=...          # never written to a file
python extraction/extract.py --metadata META.json --signals SIGNALS --unprocessed UNPROCESSED --work WORK --paths third_party/paths.json --gemini on
python -m minoru.predict --features WORK/bundle --weights weights --out scores.csv --device cuda --gemini on
```

* Each finished request is saved in `WORK/gemini/cache`, so a repeated run sends only the missing ones.
* To add Gemini to a finished run, use the same `WORK`; only the Gemini step and the last step do new work. The bundle then keeps the Gemini features,
  and `minoru.predict --gemini off` ignores them.

## Steps

[pipeline.py](pipeline.py) lists the 42 steps in order with their environments, and the optional Gemini step. Each is a module that can be run alone with `--work WORK`;
its docstring states what it reads and writes.

| directory | content |
|---|---|
| `separation/` | vocal and accompaniment stems (Mel-Band RoFormer) |
| `speech/` | transcripts, scores of the lyrics, word alignment (Whisper, Qwen3-ASR, Parakeet, MiMo, MOSS-Audio) |
| `word_embeddings/` | encoder states per word, HeartCodec statistics |
| `word_features/` | scalar features per word and per sentence |
| `clip_features/` | the 18,370 clip-level columns: ASR agreement, encoder means, HeartTranscriptor, separation, masking, degradation, quality |
| `gemini_embeddings.py` | optional: Gemini embeddings and the 4 clip-level columns computed from them |
| `bundle.py` | assembles `WORK/bundle` |
| `shared/`, `resources/` | common code; column names and word counts |
