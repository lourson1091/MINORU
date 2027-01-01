# Feature bundle format

`python -m minoru.predict --features DIR` reads one directory:

```
DIR/
  meta.json          list, one item per signal: {"signal_id", "prompt", "hearing_loss", "audio1"}
  word/*.npy         word-level inputs
  heartcodec/*.npy   sentence-level HeartCodec inputs
  gemini/*.npy       sentence-level Gemini Embedding 2 inputs (optional directory)
  clip/X.npy         clip-level matrix for LightGBM / Ridge
  clip/columns.txt   one column name per line
```

* `hearing_loss` is `"No Loss"`, `"Mild"` or `"Moderate"`. `audio1` is the hearing-loss simulated signal (44.1 kHz), absolute or relative to `DIR`.
* Rows of every array follow `meta.json`. Words of a sentence are `prompt.split()`, left-aligned and padded to a common length `L`.
* `N` = number of signals. "Ears" = 2 (left, right).

## word/

| file | shape | content |
|---|---|---|
| `local.npy` | N, L, 1090 | per-word scalars (NaN = missing) |
| `ctx.npy` | N, 815 | per-sentence scalars |
| `word_hash.npy` | N, L | integer hash of the word |
| `flags_a1.npy`, `flags_v2.npy` | N, L, 2 | Whisper word embedding available, number of frames / 10 |
| `emb_a1.npy`, `emb_v2.npy` | N, L, 2, 1280 | Whisper-large-v3 layer 32 word embeddings (Audio1, vocals) |
| `emb_g_a1.npy`, `emb_g_v2.npy` | N, 2, 1280 | Whisper-large-v3 whole-clip embeddings |
| `emb_moss_a1.npy`, `emb_moss_v.npy` | N, L, 2, 1280 | MOSS-Music (Audio1, vocals) |
| `emb_qwen_a1.npy`, `emb_muq_a1.npy`, `emb_mert_a1.npy` | N, L, 2, 1024 | Qwen3-ASR, MuQ, MERT-v2 |
| `emb_mimo_a1.npy` | N, L, 2, 1280 | MiMo-V2.5-ASR |
| `emb_mossaudio_a1.npy` | N, L, 2, 4096 | MOSS-Audio |
| `flags_<name>.npy` | N, L, 2 or more | availability flags of the embedding with the same name |

## heartcodec/

`audio1`, `audio1_std`, `vocal`, `vocal_std`: (N, 2, 512). `avail`: (N, 4), in the same order. `sc`, `sc_avail`: (N, 57).

## gemini/

`a1`, `v`, `t`: (N, 768), embeddings of Audio1, vocals and lyrics. `avail`: (N, 3). `sc`, `sc_avail`: (N, 4), cosine features.

The directory is all or nothing: if it exists, every signal must have embeddings. If it does not exist, or with `--gemini off`, the weights trained without Gemini are used.

## clip/

`X.npy`: float32, (N, number of columns). Columns are matched **by name** against `weights/clip/<mode>/columns.txt`
(18,374 with Gemini; 18,370 without, which drops the four `g1__*` columns). NaN = missing.
