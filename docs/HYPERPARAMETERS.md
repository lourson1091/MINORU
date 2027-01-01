# Hyperparameters and Experimental Settings

Settings of the submitted system (with Gemini features). Scores are on a 0–100 scale; `clip` limits them to [0, 100].
`weights/` refers to the [released weights](https://huggingface.co/lourson1091/MINORU). "training config" means the training configuration or log, which is not included in this repository.

## Vocal Separation and Word Alignment

| Hyperparameter | Value | Source |
|---|---|---|
| Separation model | Mel-Band RoFormer (`KimberleyJSN/melbandroformer`), frozen | `scripts/fetch_third_party.py` |
| Separation input | 44.1 kHz stereo, chunks of 352,800 samples, overlap 2 | `extraction/separation/mel_band_roformer.yaml` |
| Alignment model | Whisper-large-v3, frozen, bf16 | `extraction/speech/align_words.py` |
| Alignment method | cross-attention with dynamic time warping, louder ear, 16 kHz | same |
| Median filter / time resolution | 7 / 0.02 s | same |
| Word duration / minimum attention mass | 0.04–4.0 s / 0.01 | same |

## Word-Level Neural Estimator

Encoders (frozen; each ear separately; revisions in `models/pretrained.json`):

| Encoder | Layer | Dim. | Input | Precision | Source (`extraction/`) |
|---|---|---:|---|---|---|
| Whisper-large-v3 | 32 of 32 | 1280 | Audio1, Vocals; words and whole clip | bf16 | `word_embeddings/whisper_large.py` |
| MOSS-Music-8B-Thinking | 32 of 32 | 1280 | Audio1, Vocals | bf16 | `word_embeddings/moss_music_encoder.py` |
| Qwen3-ASR-1.7B | 23 of 24 | 1024 | Audio1 | bf16 | `word_embeddings/qwen_asr_encoder.py` |
| MuQ-large-msd-iter | 11 of 12 | 1024 | Audio1 | fp32 | `word_embeddings/muq_encoder.py` |
| MERT-v2-30s | `hidden_states[23]` | 1024 | Audio1 | fp32 | `word_embeddings/mert_encoder.py` |
| MiMo-Audio-Tokenizer (MiMo-V2.5-ASR) | final layer norm | 1280 | Audio1 | bf16 | `word_embeddings/mimo_encoder.py` |
| MOSS-Audio-8B-Instruct | adapter output | 4096 | Audio1 | bf16 | `word_embeddings/moss_audio_encoder.py` |
| HeartCodec | quantized latent, mean and std | 2 × 512 | Audio1, Vocals; whole clip | fp32 | `word_embeddings/heartcodec_latents.py` |
| `gemini-embedding-2` | – | 768 | Audio1, Vocals, lyrics; whole clip | – | `gemini_embeddings.py` |

Features and architecture:

| Hyperparameter | Value | Source |
|---|---|---|
| Word pooling | mean over the word interval ± 0.04 s | `extraction/word_embeddings/word_pooling.py` |
| Scalar inputs | 1,090 word-level, 815 sentence-level, 128 missing-value indicators | `minoru/word_model.py` |
| Scalar preprocessing | median imputation, standardization, limited to ±10 | same |
| Embedding preprocessing | standardization; missing = 0 | same |
| Word identity | 4,096 hash buckets, 16 dimensions | same |
| Projection | 128, GELU | same |
| MLP | 4962 → 256 → 128 → 1, GELU, sigmoid output | same |
| Dropout | 0.2 (MLP, scalar projections), 0.1 (embedding inputs, word identity) | training config |

Training and inference:

| Hyperparameter | Value | Source |
|---|---|---|
| Optimizer | AdamW, learning rate 1e-3 (constant), weight decay 1e-4 | training config |
| Batch size | 128 sentences | training config |
| Steps | 222 (1.75 epochs), no early stopping | training config |
| Gradient clipping | norm 5.0 | training config |
| Loss | 0.5 × word cross-entropy + 1.0 × sentence squared error | training config |
| EMA decay | 0.99, bias-corrected | training config |
| Networks | 5 folds × 3 seeds (42, 43, 44) | `weights/word/gemini/info.json` |
| Precision | fp32 | `minoru/word_model.py` |

## Beta-Binomial Modeling

| Hyperparameter | Value | Source |
|---|---|---|
| Input | 24 statistics of the word probabilities, standardized | `minoru/beta.py`: `FEATURES` |
| Network | 24 → 32 → 2, GELU, dropout 0.1 | `weights/beta/gemini/`; training config |
| Initialization | last layer 0; `kappa` = 4 | training config |
| Range of `mu` / `kappa` | [1e-4, 1 − 1e-4] / [0.05, 1e4] | `minoru/beta.py`; training config |
| Training input | out-of-fold word probabilities | training config |
| Loss | Beta-Binomial negative log-likelihood | training config |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-3, batch size 256 | training config |
| Epochs | at most 60, patience 6 on fold 0, then refit on all data (2, 1, 1 epochs) | training config |
| Seeds | 0, 1, 2 | training config |
| Inference | 100 × `mu`; mean of 3 heads, `clip`, mean of 5 folds | `minoru/beta.py` |

## LightGBM

| Hyperparameter | Value | Source |
|---|---|---|
| Version / objective | 4.7.0 / L2 regression | `requirements.txt`; `weights/clip/gemini/lgbm_fold*.txt` |
| Features | 18,374 columns (12,800 encoder means, 5,570 others, 4 Gemini) | `weights/clip/gemini/columns.txt` |
| Trees / learning rate | 600 / 0.03, no early stopping | `weights/clip/gemini/lgbm_fold*.txt` |
| Leaves / depth / minimum samples in a leaf | 15 / 5 / 80 | same |
| Row / column sampling | 0.8 (every iteration) / 0.8 | same |
| L1 / L2 | 0.1 / 1.0 | same |
| Seed | 42 | same |
| Models | 5 folds; `clip`, then mean | `minoru/clip_models.py` |

Encoder means (Audio1 and Vocals, `extraction/clip_features/asr_encoder_*.py`): Whisper-large-v3 layer 32, WavLM-large 21, MERT-v1-330M 9, MuQ 11, Qwen3-ASR 23, Parakeet-TDT-0.6B-v2 20.

## Ridge

| Hyperparameter | Value | Source |
|---|---|---|
| Features | same 18,374 columns | `weights/clip/gemini/columns.txt` |
| Preprocessing | median imputation, standardization | `weights/clip/gemini/ridge_fold*.npz` |
| Alpha | 100,000 (from 30,000, 100,000, 300,000) | same: `alpha` |
| Scale of the 4 Gemini columns | 16 (from 1, 16, 32) | same: `colw` |
| Selection | 3-fold inner cross-validation in each fold, lowest RMSE | training config |
| Solver | `lsqr`, tolerance 1e-4, at most 5,000 iterations | training config |
| Models | 5 folds; `clip`, then mean | `minoru/clip_models.py` |

## Listener-Response Model

| Hyperparameter | Value | Source |
|---|---|---|
| Base model | Whisper-small, fine-tuned except the encoder position embeddings | `minoru/listener.py`; training config |
| Input | Audio1, mean of both ears, 16 kHz, first 12 s; severity as text | `minoru/listener.py` |
| Target / loss | typed response / token cross-entropy | training config |
| Optimizer | AdamW, learning rate 1e-5, weight decay 0.01 | training config |
| Schedule | 100 warmup steps, then linear decay to 0 | training config |
| Batch size / epochs | 32 / 2 (610 steps), no early stopping | training config |
| Gradient clipping / EMA decay | norm 1.0 / 0.995 | training config |
| Precision / seed | bf16 autocast / 42 | training config |
| Models | 5; each trained on 3 of 5 folds and calibrated on a fourth | training config |
| Calibration | linear for each severity, least squares | `weights/listener/calibration.json` |
| Inference | teacher forcing on the lyrics, fp32, batch size 1; calibration, `clip`, mean | `minoru/listener.py` |

## Lexical Difficulty Correction

| Hyperparameter | Value | Source |
|---|---|---|
| Smoothing constant | 20 | `minoru/lexical.py`: `PRIOR` |
| Vocabulary | 2,776 words | `weights/lexical/lexicon.json` |
| Regression | Ridge, alpha 1, on the mean word effect and its product with the severity | `minoru/lexical.py`; training config |
| Target | score − base prediction (out-of-fold) | training config |

## Final Fusion

```
base  = clip(0.70 * word-level + 0.15 * LightGBM + 0.15 * Ridge)
final = clip(0.85 * clip(base + lexical correction) + 0.15 * listener-response)
```

Source: `minoru/predict.py`.

## Use of official labels

No model was trained on official validation or evaluation labels. 
