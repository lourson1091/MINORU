"""HeartCodec: per-clip statistics of the quantized latent (RVQ) of Audio1, the Audio2 vocal stem and Audio2.

Reads  WORK/inputs.json, WORK/stems/audio2/<id>/vocals.flac
Writes WORK/word_embeddings/heartcodec/   one row per signal, in the order of inputs.json
         audio1.npy, vocal.npy           float32 (signals, 2 ears, 512)  mean latent over time (vocal = Audio2 vocal stem)
         audio1_std.npy, vocal_std.npy   float32 (signals, 2 ears, 512)  standard deviation over time
         avail.npy                       bool (signals, 4)               audio1, audio1_std, vocal, vocal_std
         sc.npy                          float32 (signals, 57)           code statistics (names: scalar_names())
         sc_avail.npy                    float32 (signals, 57)           1 where the statistic is defined; written last
Environment: heart (float32 matrix products depend on its numpy build).

``--fetch-quantizer`` downloads the 17 MB of quantizer weights of HeartMuLa/HeartCodec-oss-20260123 (not the 6.6 GB
decoder) into the Hugging Face cache and exits; needed once.
"""
from __future__ import annotations

import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from shared.workdir import Work, parse_work, save_array
from word_embeddings.word_pooling import load_ears, snapshot

RATE = 24000
CHUNK = 714240                  # 29.76 s, the length the encoder processes at once
N_QUANTIZERS, CODEBOOK, DIM = 8, 8192, 512
QUANTIZER_REPO = "HeartMuLa/HeartCodec-oss-20260123"
QUANTIZER_REVISION = "f889dab0532cfa4bf459f2a3367eb6d346b8eeda"
QUANTIZER_SHARD = "model-00001-of-00002.safetensors"
QUANTIZER_PREFIX = "flow_matching.vq_embed."
SOURCES = ("a1", "v", "a2")     # Audio1, Audio2 vocal stem, Audio2
PAIRS = (("a1", "v"), ("a1", "a2"))


# ------------------------------------------------------------------ quantizer weights
def quantizer_file(work: Work) -> Path:
    return (Path(work.paths()["hf_hub"]) / f"models--{QUANTIZER_REPO.replace('/', '--')}__rvq_slice"
            / "snapshots" / QUANTIZER_REVISION / "rvq.safetensors")


def fetch_quantizer(target: Path) -> None:
    """Range requests for the quantizer tensors of the decoder checkpoint, saved as a small safetensors file."""
    url = f"https://huggingface.co/{QUANTIZER_REPO}/resolve/{QUANTIZER_REVISION}/{QUANTIZER_SHARD}"

    def get(first: int, last: int) -> bytes:
        request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
        return urllib.request.urlopen(request, timeout=120).read()

    n = struct.unpack("<Q", get(0, 7))[0]
    header = json.loads(get(8, 8 + n - 1))
    names = sorted(k for k in header if k.startswith(QUANTIZER_PREFIX))
    low = min(header[k]["data_offsets"][0] for k in names)
    high = max(header[k]["data_offsets"][1] for k in names)
    data = get(8 + n + low, 8 + n + high - 1)
    if len(data) != high - low:
        raise RuntimeError(f"range request returned {len(data)} bytes, expected {high - low}")
    sliced = {}
    for k in names:
        start, stop = header[k]["data_offsets"]
        sliced[k[len(QUANTIZER_PREFIX):]] = {"dtype": header[k]["dtype"], "shape": header[k]["shape"],
                                             "data_offsets": [start - low, stop - low]}
    encoded = json.dumps(sliced, separators=(",", ":")).encode()
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".tmp")
    partial.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    partial.replace(target)


# ------------------------------------------------------------------ model
class Encoder:
    """One mono ear at 24 kHz -> RVQ codes [T, 8] at 12.5 Hz."""

    def __init__(self, model: Path, quantizer: Path) -> None:
        import torch
        from heartlib.heartcodec.models.encoder import HeartCodecEncoder
        from safetensors.torch import load_file as load_torch
        from vector_quantize_pytorch import ResidualVQ

        torch.set_float32_matmul_precision("high")          # TF32, as in the training features
        torch.backends.cudnn.allow_tf32 = True
        self.torch = torch
        encoder = HeartCodecEncoder(json.loads((model / "config.json").read_text(encoding="utf-8")))
        state = load_torch(str(model / "encoder.safetensors"), device="cpu")
        encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()}, strict=True)
        self.encoder = encoder.to("cuda", dtype=torch.float32).eval()
        rvq = ResidualVQ(dim=DIM, codebook_size=CODEBOOK, decay=0.9, commitment_weight=1.0, threshold_ema_dead_code=2,
                         use_cosine_sim=False, codebook_dim=32, num_quantizers=N_QUANTIZERS)
        rvq.load_state_dict(load_torch(str(quantizer), device="cpu"), strict=True)
        self.quantizer = rvq.to("cuda", dtype=torch.float32).eval().requires_grad_(False)

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        torch = self.torch
        n = len(wave)
        x = torch.from_numpy(wave).unsqueeze(0).expand(2, -1)       # the model is stereo: the ear is duplicated
        n_chunks = (n + CHUNK - 1) // CHUNK
        x = torch.nn.functional.pad(x, (0, n_chunks * CHUNK - n))
        chunks = x.reshape(2, n_chunks, CHUNK).permute(1, 0, 2)
        codes = []
        with torch.inference_mode():
            for c in range(n_chunks):
                batch = torch.nn.functional.pad(chunks[c:c + 1], (0, 240)).to("cuda", torch.float32)
                _, indices, _ = self.quantizer(self.encoder(batch).to(torch.float32))
                codes.append(indices.reshape(-1, N_QUANTIZERS).cpu())
        return torch.cat(codes, 0)[:int(n / RATE * 12.5) + 1].numpy().astype(np.int16)


class Latents:
    """Codes [T, 8] -> quantized latent [T, 512] in numpy (sum of the codebook vectors, then the output projection)."""

    def __init__(self, quantizer: Path) -> None:
        state = load_file(str(quantizer))
        self.embed = np.stack([state[f"layers.{q}._codebook.embed"][0] for q in range(N_QUANTIZERS)]).astype(np.float32)
        self.weight = state["project_out.weight"].astype(np.float32)
        self.bias = state["project_out.bias"].astype(np.float32)

    def __call__(self, codes: np.ndarray) -> np.ndarray:
        summed = sum(self.embed[q][codes[:, q].astype(np.int64)] for q in range(N_QUANTIZERS))
        return (summed @ self.weight.T + self.bias).astype(np.float32)


# ------------------------------------------------------------------ the 57 scalars
def scalar_names() -> list[str]:
    names = []
    for s in SOURCES:
        names += [f"hcg_{s}_ent_q{q}" for q in range(N_QUANTIZERS)]
        names += [f"hcg_{s}_uniq", f"hcg_{s}_rep1", f"hcg_{s}_n_frames"]
    for x, y in PAIRS:
        names += [f"hcg_lat_cos_{x}_{y}", f"hcg_lat_l2_{x}_{y}", f"hcg_frame_cos_{x}_{y}"]
        names += [f"hcg_agree_{x}_{y}_q{q}" for q in range(N_QUANTIZERS)] + [f"hcg_agree_{x}_{y}_mean"]
    return names


def _entropy(x: np.ndarray) -> float:
    counts = np.unique(x, return_counts=True)[1]
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def scalar_row(codes: dict[str, np.ndarray], latents: dict[str, np.ndarray]) -> np.ndarray:
    """codes [T, 2 ears, 8] and latents [T, 2 ears, 512] per source -> the 57 values (NaN where undefined)."""
    values: dict[str, float] = {}
    for s in SOURCES:
        c = codes[s]
        n = c.shape[0]
        for q in range(N_QUANTIZERS):                       # token entropy, normalised by log(T)
            values[f"hcg_{s}_ent_q{q}"] = float(np.mean([_entropy(c[:, e, q]) / max(np.log(n), 1e-12) for e in range(2)]))
        values[f"hcg_{s}_uniq"] = float(np.mean(                        # distinct tokens per frame
            [float(np.mean([len(np.unique(c[:, e, q])) / n for q in range(N_QUANTIZERS)])) for e in range(2)]))
        values[f"hcg_{s}_rep1"] = float(np.nanmean(                     # adjacent repeats of codebook 0
            [float((c[1:, e, 0] == c[:-1, e, 0]).mean()) if n > 1 else float("nan") for e in range(2)]))
        values[f"hcg_{s}_n_frames"] = n
    for x, y in PAIRS:
        hi = min(codes[x].shape[0], codes[y].shape[0])
        agree = np.mean([(codes[x][:hi, e] == codes[y][:hi, e]).mean(axis=0) for e in range(2)], axis=0)
        for q in range(N_QUANTIZERS):
            values[f"hcg_agree_{x}_{y}_q{q}"] = float(agree[q])
        values[f"hcg_agree_{x}_{y}_mean"] = float(agree.mean())
        cosines, distances = [], []
        for e in range(2):                                  # between the time-averaged latents
            a, b = latents[x][:hi, e].mean(axis=0), latents[y][:hi, e].mean(axis=0)
            cosines.append(1.0 - float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))
            distances.append(float(np.linalg.norm(a - b)))
        values[f"hcg_lat_cos_{x}_{y}"] = float(np.mean(cosines))
        values[f"hcg_lat_l2_{x}_{y}"] = float(np.mean(distances))
        a, b = latents[x][:hi], latents[y][:hi]             # frame by frame
        cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
        values[f"hcg_frame_cos_{x}_{y}"] = float(1.0 - cos.mean())
    return np.array([values[name] for name in scalar_names()], dtype=np.float32)


def main() -> None:
    args = parse_work(__doc__, fetch_quantizer={"action": "store_true", "help": "download the quantizer weights and exit"})
    work: Work = args.work
    quantizer = quantizer_file(work)
    if args.fetch_quantizer:
        if not quantizer.is_file():
            fetch_quantizer(quantizer)
        return
    out = work.root / "word_embeddings" / "heartcodec"
    if (out / "sc_avail.npy").is_file():
        return
    if not quantizer.is_file():
        raise FileNotFoundError(f"{quantizer}: run this module once with --fetch-quantizer")
    signals = work.signals()
    encoder = Encoder(snapshot(work, "HeartMuLa/HeartCodec-oss-encoder"), quantizer)
    latent_of = Latents(quantizer)
    stats = {name: np.zeros((len(signals), 2, DIM), np.float32) for name in ("audio1", "audio1_std", "vocal", "vocal_std")}
    scalars = np.full((len(signals), len(scalar_names())), np.nan, np.float32)
    for row, signal in enumerate(signals):
        files = {"a1": signal.audio1, "v": work.stem("audio2", signal.signal_id), "a2": signal.audio2}
        codes, latents = {}, {}
        for s in SOURCES:
            codes[s] = np.stack([encoder(wave) for wave in load_ears(files[s], RATE)], axis=1)      # [T, 2, 8]
            latents[s] = np.stack([latent_of(codes[s][:, e]) for e in range(2)], axis=1)            # [T, 2, 512]
        for name, s in (("audio1", "a1"), ("vocal", "v")):
            stats[name][row], stats[f"{name}_std"][row] = latents[s].mean(0), latents[s].std(0)
        scalars[row] = scalar_row(codes, latents)
        if (row + 1) % 100 == 0 or row + 1 == len(signals):
            print(f"heartcodec: {row + 1}/{len(signals)}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for name, values in stats.items():
        save_array(out / f"{name}.npy", values)
    save_array(out / "avail.npy", np.ones((len(signals), len(stats)), dtype=bool))
    save_array(out / "sc.npy", scalars)
    save_array(out / "sc_avail.npy", np.isfinite(scalars).astype(np.float32))


if __name__ == "__main__":
    main()
