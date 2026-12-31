"""Word-Level Neural Estimator: per-word recognition probability from pooled features (5 folds x 3 seeds).

Module names mirror the training checkpoints, so ``load_state_dict(strict=True)`` checks the architecture.
Only inference is implemented (no dropout).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from .features import EXTRA_BLOCKS, WHISPER_EMB, FeatureBundle

PROJ = 128
WORD_BUCKETS = 4096
LOCAL_DIM, CTX_DIM = 1222, 815          # 1,090 local scalars + 128 missing indicators + 4 alignment flags
HEAD_IN = 4962
GEMINI_DIM, HEARTCODEC_DIM, HEARTCODEC_SCALARS = 768, 512, 57
HEARTCODEC_SLOTS = ("audio1", "audio1_std", "vocal", "vocal_std")
CLIP_Z = 10.0


def _lin(d_in: int, d_out: int = PROJ) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_out), nn.GELU())


def _fuse(share: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """[..., 2 ears, D] -> shared projection -> (ear mean, |left - right|)."""
    z = share(x)
    return torch.cat([z.mean(dim=-2), (z[..., 0, :] - z[..., 1, :]).abs()], dim=-1)


class _Extra(nn.Module):
    def __init__(self, dim: int, vocal: bool) -> None:
        super().__init__()
        self.vocal = vocal
        self.share = _lin(dim)
        if vocal:
            self.diff_signed, self.diff_abs = _lin(dim), _lin(dim)

    def forward(self, a1, v, flags):
        parts = [_fuse(self.share, a1)]
        if self.vocal:
            delta = a1 - v
            parts += [_fuse(self.share, v), self.diff_signed(delta).mean(dim=-2), self.diff_abs(delta.abs()).mean(dim=-2)]
        parts.append(flags)
        return torch.cat(parts, dim=-1)


class _Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(HEAD_IN, 256), nn.GELU(), nn.Identity(), nn.Linear(256, 128), nn.GELU(), nn.Identity(), nn.Linear(128, 1))


class _Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.local = _lin(LOCAL_DIM)
        self.ctx = _lin(CTX_DIM)
        self.word = nn.Embedding(WORD_BUCKETS, 16)
        self.share, self.diff_signed, self.diff_abs = _lin(1280), _lin(1280), _lin(1280)
        self.extras = nn.ModuleList([_Extra(dim, vocal) for _, dim, vocal in EXTRA_BLOCKS])
        self.head = _Head()


class _Gemini(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p_audio, self.p_text = _lin(GEMINI_DIM), _lin(GEMINI_DIM)

    def forward(self, batch):
        flags = batch["gem_flags"]
        parts = [(self.p_text if k == "t" else self.p_audio)(batch[f"gem_{k}"]) * flags[:, j:j + 1] for j, k in enumerate(("a1", "v", "t"))]
        return torch.cat(parts + [batch["gem_sc"], flags], dim=-1)


class _Inner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = _Base()
        self.gem = _Gemini()


class _HeartCodec(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.ModuleDict({"audio": _lin(HEARTCODEC_DIM), "audio_std": _lin(HEARTCODEC_DIM)})

    def forward(self, batch):
        flags = batch["hc_flags"]
        parts = []
        for j, slot in enumerate(HEARTCODEC_SLOTS):
            h = self.proj["audio_std" if slot.endswith("_std") else "audio"](batch[f"hc_{slot}"])   # [B, 2, PROJ]
            h = torch.cat([h.mean(dim=1), (h[:, 0] - h[:, 1]).abs()], dim=-1)
            parts.append(h * flags[:, j:j + 1])
        return torch.cat(parts + [batch["hc_sc"], flags], dim=-1)


class WordNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inner = _Inner()
        self.gblocks = nn.ModuleList([_HeartCodec()])

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """-> word logits [B, L]."""
        b = self.inner.base
        length = batch["local"].shape[1]
        per_word = lambda x: x.unsqueeze(1).expand(-1, length, -1)  # noqa: E731
        a1, v2 = batch["a1"], batch["v2"]
        delta = a1 - v2
        ga1, gv2 = batch["g_a1"], batch["g_v2"]
        parts = [b.local(batch["local"]), per_word(b.ctx(batch["ctx"])), b.word(batch["word_hash"]),
                 _fuse(b.share, a1), _fuse(b.share, v2), b.diff_signed(delta).mean(dim=-2), b.diff_abs(delta.abs()).mean(dim=-2),
                 per_word(torch.cat([b.share(ga1).mean(dim=-2), b.share(gv2).mean(dim=-2), b.diff_signed(ga1 - gv2).mean(dim=-2)], dim=-1))]
        for block, (name, _, vocal) in zip(b.extras, EXTRA_BLOCKS):
            parts.append(block(batch[f"{name}_a1"], batch[f"{name}_v"] if vocal else None, batch[f"flags_{name}"]))
        parts.append(per_word(self.inner.gem(batch)))
        parts.append(per_word(self.gblocks[0](batch)))
        return b.head.seq(torch.cat(parts, dim=-1)).squeeze(-1)


class FoldPreprocess:
    """Training-fold statistics (nothing is fitted on the data being scored)."""

    def __init__(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            self.z = {k: z[k] for k in z.files}

    def _std(self, x: np.ndarray, name: str, device: str) -> torch.Tensor:
        t = torch.from_numpy(np.array(x)).to(device).float()
        mean = torch.from_numpy(self.z[f"{name}.mean"]).to(device)
        std = torch.from_numpy(self.z[f"{name}.std"]).to(device)
        t = torch.where(torch.isfinite(t), t, mean)          # missing -> the training mean (zero after standardisation)
        return (t - mean) / std

    def _z(self, x: np.ndarray, name: str, device: str) -> torch.Tensor:
        t = torch.from_numpy(np.array(x)).to(device).float()
        return (t - torch.from_numpy(self.z[f"{name}.mean"]).to(device)) / torch.from_numpy(self.z[f"{name}.std"]).to(device)

    def batch(self, fb: FeatureBundle, idx: np.ndarray, device: str, use_gemini: bool) -> dict[str, torch.Tensor]:
        z, w = self.z, fb.word
        real = fb.real[idx]
        local = np.array(w["local"][idx])
        nan = np.isnan(local)
        scaled = (np.where(nan, z["local_median"][None, None, :], local) - z["local_median"]) / z["local_std"]
        scaled = np.clip(scaled, -CLIP_Z, CLIP_Z).astype(np.float32)
        final = np.concatenate([scaled, nan[:, :, z["indicator_columns"]].astype(np.float32), w["flags_a1"][idx], w["flags_v2"][idx]], axis=-1)
        final = np.where(real[..., None], final, 0.0).astype(np.float32)
        ctx = np.array(w["ctx"][idx])
        ctx = (np.where(np.isnan(ctx), z["ctx_median"][None, :], ctx) - z["ctx_median"]) / z["ctx_std"]
        ctx = np.clip(ctx, -CLIP_Z, CLIP_Z).astype(np.float32)
        out = {"local": torch.from_numpy(final).to(device), "ctx": torch.from_numpy(ctx).to(device),
               "word_hash": torch.from_numpy((np.array(w["word_hash"][idx]) % WORD_BUCKETS).astype(np.int64)).to(device)}
        for key, name in (("a1", "a1"), ("v2", "v2"), ("g_a1", "g_a1"), ("g_v2", "g_v2")):
            out[key] = self._std(w[f"emb_{name}"][idx], f"emb.{name}", device)
        for name, _, vocal in EXTRA_BLOCKS:
            sources = [f"{name}_a1"] + ([f"{name}_v"] if vocal else [])
            for s in sources:
                out[s] = self._std(w[f"emb_{s}"][idx], f"emb.{s}", device)
            flags = np.concatenate([w[f"flags_{s}"][idx] for s in sources], axis=-1) * real[..., None]
            out[f"flags_{name}"] = torch.from_numpy(flags.astype(np.float32)).to(device)
        n = len(idx)
        if use_gemini:
            g = fb.gemini
            flags = torch.from_numpy(np.array(g["avail"][idx])).to(device).float()
            for j, k in enumerate(("a1", "v", "t")):
                out[f"gem_{k}"] = self._z(g[k][idx], f"gem.{k}", device) * flags[:, j:j + 1]
            ok = torch.from_numpy(np.array(g["sc_avail"][idx])).to(device).float()
            out["gem_sc"] = self._z(g["sc"][idx], "gem.scalars", device) * ok
            out["gem_flags"] = flags
        else:   # the no-Gemini weights were trained with exactly these zeros
            for k in ("a1", "v", "t"):
                out[f"gem_{k}"] = torch.zeros((n, GEMINI_DIM), device=device)
            out["gem_sc"] = torch.zeros((n, 4), device=device)
            out["gem_flags"] = torch.zeros((n, 3), device=device)
        h = fb.heartcodec
        flags = torch.from_numpy(np.array(h["avail"][idx])).to(device).float()
        out["hc_flags"] = flags
        for j, slot in enumerate(HEARTCODEC_SLOTS):
            out[f"hc_{slot}"] = self._z(h[slot][idx], f"hc.{slot}", device) * flags[:, j:j + 1, None]
        ok = torch.from_numpy(np.array(h["sc_avail"][idx])).to(device).float()
        out["hc_sc"] = self._z(h["sc"][idx], "hc.sc", device) * ok
        return out


def predict_words(weights: str | Path, fb: FeatureBundle, use_gemini: bool, device: str = "cpu", batch_size: int = 128) -> np.ndarray:
    """Word probabilities [fold, seed, S, L] (NaN on padding)."""
    weights = Path(weights)
    info = json.loads((weights / "info.json").read_text())
    n, length = fb.real.shape
    out = np.full((info["folds"], len(info["seeds"]), n, length), np.nan)
    model = WordNet().to(device).eval()
    for k in range(info["folds"]):
        pre = FoldPreprocess(weights / f"fold{k}" / "preprocess.npz")
        states = [load_file(str(weights / f"fold{k}" / f"seed{s}.safetensors")) for s in info["seeds"]]
        for start in range(0, n, batch_size):
            idx = np.arange(start, min(start + batch_size, n))
            batch = pre.batch(fb, idx, device, use_gemini)
            for j, state in enumerate(states):
                model.load_state_dict(state, strict=True)
                with torch.inference_mode():
                    p = torch.sigmoid(model(batch)).double().cpu().numpy()
                out[k, j, idx] = np.where(fb.real[idx], p, np.nan)
    return out
