"""What the hearing-loss simulation changed: Audio1 against Audio2 after alignment by one global lag (416 columns).

STFT (2048 / 512, Hann) -> 64 mel bins pooled into 16 bands, then feature groups:
  d1__a1_*, d1__a2_*   one recording: band levels, spectral shape, envelope, modulation, stereo
  d1__mel_*            band-level differences, correlations, energy ratios, attenuation
  d1__env_*, d1__al_*  envelope differences; quality of the alignment
  d1__ste_*            per-ear attenuation, better / worse ear, interaural level and coherence differences
  d1__sev_*            severity, one-hot
The better ear of a difference is the one with the smaller attenuation in bands 8-15. Missing values are NaN.

Reads   WORK/inputs.json and the two recordings (44.1 kHz)
Writes  WORK/clip_features/audio_degradation.npz
Environment: main.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from clip_features.audio_common import group_path, model_columns, save_group
from shared.audio import read_stereo
from shared.workdir import SEVERITIES, Signal, parse_work

SR = 44100
N_FFT = 2048
HOP = 512
N_MEL = 64
N_BAND = 16  # 4 Mel bins per band
FMIN, FMAX = 50.0, 20000.0
ENV_FRAME, ENV_HOP = 512, 128
MAX_LAG_MS = 300.0
ACTIVE_DB = 40.0  # frames within 40 dB of the loudest frame of the reference signal are "active"
EPS = 1e-10
HIGH_BANDS = slice(8, 16)

_window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
_mel_fb: np.ndarray | None = None
_freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR).astype(np.float32)
# 4 broad interaural-coherence bands (Hz)
COH_EDGES = (0.0, 500.0, 2000.0, 6000.0, SR / 2 + 1)
MOD_EDGES = ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0))
QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def mel_filterbank() -> np.ndarray:
    global _mel_fb
    if _mel_fb is None:
        import librosa

        _mel_fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MEL, fmin=FMIN, fmax=FMAX, htk=False, norm="slaney").astype(np.float32)
    return _mel_fb


# alignment
def _frame_rms(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    n = 1 + max(0, (len(x) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    seg = x[np.minimum(idx, len(x) - 1)]
    return np.sqrt((seg.astype(np.float64) ** 2).mean(axis=1))


def mono_envelope(x: np.ndarray) -> np.ndarray:
    """RMS envelope of the stereo signal (power summed over the two ears), 128-sample hop."""
    return _frame_rms(np.sqrt((x.astype(np.float64) ** 2).mean(axis=1)), ENV_FRAME, ENV_HOP)


def align(a1: np.ndarray, a2: np.ndarray) -> dict:
    """Global integer-sample lag between Audio1 and Audio2 by normalised cross-correlation of the RMS envelopes.

    ``lag > 0``: Audio1 is delayed w.r.t. Audio2 (a1[t] ~ a2[t - lag]). Returns the lag, the quality measures and the cropped aligned pair.
    """
    e1, e2 = mono_envelope(a1), mono_envelope(a2)
    e1 = e1 - e1.mean()
    e2 = e2 - e2.mean()
    n = len(e1) + len(e2)
    nfft = 1 << int(np.ceil(np.log2(n)))
    cc = np.fft.irfft(np.fft.rfft(e1, nfft) * np.conj(np.fft.rfft(e2, nfft)), nfft)  # cc[k] = sum e1[t+k] e2[t]
    denom = np.sqrt((e1 ** 2).sum() * (e2 ** 2).sum()) + EPS
    max_k = int(round(MAX_LAG_MS / 1000.0 * SR / ENV_HOP))
    ks = np.arange(-max_k, max_k + 1)
    vals = cc[ks % nfft] / denom
    j = int(np.argmax(vals))
    k = int(ks[j])
    frac = 0.0
    if 0 < j < len(vals) - 1:  # parabolic refinement
        y0, y1, y2 = vals[j - 1], vals[j], vals[j + 1]
        d = y0 - 2 * y1 + y2
        if d < 0:
            frac = float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))
    lag = int(round((k + frac) * ENV_HOP))
    peak = float(vals[j])
    guard = int(round(0.030 * SR / ENV_HOP))
    side = vals.copy()
    side[max(0, j - guard): j + guard + 1] = -np.inf
    sidelobe = float(side.max()) if np.isfinite(side.max()) else float("nan")
    s1, s2 = (lag, 0) if lag >= 0 else (0, -lag)
    m = min(len(a1) - s1, len(a2) - s2)
    m = max(m, 0)
    b1, b2 = a1[s1: s1 + m], a2[s2: s2 + m]
    wave = float((b1 * b2).sum() / (np.sqrt((b1.astype(np.float64) ** 2).sum() * (b2.astype(np.float64) ** 2).sum()) + EPS)) if m else float("nan")
    return {
        "lag": lag, "peak": peak, "sidelobe": sidelobe, "overlap": m, "a1": b1, "a2": b2, "wave_corr": wave,
        "identical": bool(len(a1) == len(a2) and np.array_equal(a1, a2)),
    }


# spectro-temporal front end
def stft(x: np.ndarray) -> np.ndarray:
    """x: (T,) -> complex (frames, bins); centre-padded with zeros."""
    pad = N_FFT // 2
    xp = np.pad(x.astype(np.float32), (pad, pad))
    n = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(xp[idx] * _window, axis=-1)


class Spec:
    """Per-ear spectro-temporal quantities of one signal (both ears)."""

    def __init__(self, x: np.ndarray):
        S = [stft(x[:, c]) for c in range(2)]
        self.S = S
        self.P = [(np.abs(s) ** 2).astype(np.float32) for s in S]
        fb = mel_filterbank()
        self.mel = [p @ fb.T for p in self.P]  # (frames, 64) power
        self.band = [m.reshape(m.shape[0], N_BAND, N_MEL // N_BAND).sum(-1) for m in self.mel]  # (frames, 16) power
        self.band_db = [10 * np.log10(b + EPS) for b in self.band]
        self.frame_db = [10 * np.log10(p.sum(1) + EPS) for p in self.P]  # (frames,)

    def active(self, ref: "Spec | None" = None) -> np.ndarray:
        r = ref or self
        e = 10 * np.log10(r.P[0].sum(1) + r.P[1].sum(1) + EPS)
        return e > e.max() - ACTIVE_DB


def _q(v: np.ndarray, qs=QS) -> list[float]:
    return list(np.quantile(v, qs)) if v.size else [np.nan] * len(qs)


def _mean(v) -> float:
    return float(np.mean(v)) if np.size(v) else float("nan")


def _std(v) -> float:
    return float(np.std(v)) if np.size(v) else float("nan")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-12 else float("nan")


def spectral_shape(P: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Frame-wise centroid / rolloff(85 %) / flatness / flux of one ear's power spectrogram (frames, bins), restricted to ``mask`` frames."""
    Pm = P[mask]
    if Pm.shape[0] < 2:
        z = np.array([])
        return {"centroid": z, "rolloff": z, "flatness": z, "flux": z}
    tot = Pm.sum(1) + EPS
    centroid = (Pm * _freqs).sum(1) / tot
    cum = np.cumsum(Pm, axis=1)
    rolloff = _freqs[np.minimum((cum < 0.85 * tot[:, None]).sum(1), len(_freqs) - 1)]
    gm = np.exp(np.log(Pm[:, 1:] + EPS).mean(1))
    flatness = gm / (Pm[:, 1:].mean(1) + EPS)
    nrm = Pm / tot[:, None]
    flux = np.sqrt(((np.diff(nrm, axis=0)) ** 2).sum(1))
    return {"centroid": centroid, "rolloff": rolloff, "flatness": flatness, "flux": flux}


def frame_env_db(sp: Spec) -> np.ndarray:
    """Stereo frame level in dB (power summed over both ears)."""
    return 10 * np.log10(sp.P[0].sum(1) + sp.P[1].sum(1) + EPS)


def modulation_bands(env_db: np.ndarray) -> list[float]:
    """Relative power of the frame-level envelope in four modulation-frequency bands (fraction of the 0.5-32 Hz power)."""
    if env_db.size < 32:
        return [np.nan] * len(MOD_EDGES)
    e = 10 ** (env_db / 20.0)
    e = e - e.mean()
    ps = np.abs(np.fft.rfft(e * np.hanning(len(e)))) ** 2
    f = np.fft.rfftfreq(len(e), HOP / SR)
    tot = ps[(f >= 0.5) & (f < 32)].sum() + EPS
    return [float(ps[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in MOD_EDGES]


def coherence_bands(sp: Spec, mask: np.ndarray) -> list[float]:
    """Mean per-frame interaural coherence |sum L R*| / sqrt(sum|L|^2 sum|R|^2) in four broad bands, over active frames."""
    L, R = sp.S[0][mask], sp.S[1][mask]
    out = []
    for lo, hi in zip(COH_EDGES[:-1], COH_EDGES[1:]):
        sel = (_freqs >= lo) & (_freqs < hi)
        if L.shape[0] < 1 or not sel.any():
            out.append(np.nan)
            continue
        l, r = L[:, sel], R[:, sel]
        c = np.abs((l * np.conj(r)).sum(1)) / (np.sqrt((np.abs(l) ** 2).sum(1) * (np.abs(r) ** 2).sum(1)) + EPS)
        out.append(float(c.mean()))
    return out


def ild_bands(sp: Spec, mask: np.ndarray) -> list[float]:
    """Mean interaural level difference L - R (dB) in four contiguous groups of four Mel bands, over active frames."""
    d = (sp.band_db[0] - sp.band_db[1])[mask]
    if d.shape[0] < 1:
        return [np.nan] * 4
    return [float(d[:, i * 4: (i + 1) * 4].mean()) for i in range(4)]


# feature groups
def single_group(prefix: str, sp: Spec) -> dict[str, float]:
    """Features of ONE signal (stereo). Ear-mean band / spectral / envelope statistics, ear asymmetry, stereo cues."""
    f: dict[str, float] = {}
    mask = sp.active()
    ears = (0, 1)
    # band dB statistics (ear mean over active frames)
    for b in range(N_BAND):
        vals = [sp.band_db[e][mask, b] for e in ears]
        f[f"{prefix}band{b:02d}_mean"] = _mean([_mean(v) for v in vals])
        f[f"{prefix}band{b:02d}_std"] = _mean([_std(v) for v in vals])
        qs = [_q(v, (0.1, 0.9)) for v in vals]
        f[f"{prefix}band{b:02d}_q10"] = _mean([q[0] for q in qs])
        f[f"{prefix}band{b:02d}_q90"] = _mean([q[1] for q in qs])
    # spectral shape
    sh = [spectral_shape(sp.P[e], mask) for e in ears]
    for key in ("centroid", "rolloff", "flatness", "flux"):
        f[f"{prefix}spec_{key}_mean"] = _mean([_mean(s[key]) for s in sh])
        f[f"{prefix}spec_{key}_std"] = _mean([_std(s[key]) for s in sh])
    # envelope (stereo frame level)
    env = frame_env_db(sp)
    ea = env[mask]
    for q, v in zip(QS, _q(ea)):
        f[f"{prefix}env_q{int(q * 100):02d}"] = float(v)
    f[f"{prefix}env_mean"], f[f"{prefix}env_std"] = _mean(ea), _std(ea)
    f[f"{prefix}env_range_q95_q05"] = f[f"{prefix}env_q95"] - f[f"{prefix}env_q05"]
    f[f"{prefix}env_variability"] = _std(np.diff(env)) if env.size > 2 else np.nan
    for (lo, hi), v in zip(MOD_EDGES, modulation_bands(env)):
        f[f"{prefix}mod_{int(lo)}_{int(hi)}hz"] = v
    # level / crest factor / noise floor / activity
    f[f"{prefix}crest_db"] = float(env.max() - np.mean(env)) if env.size else np.nan
    f[f"{prefix}noise_floor_db"] = float(np.quantile(env, 0.05)) if env.size else np.nan
    f[f"{prefix}active_frac"] = float(mask.mean())
    f[f"{prefix}duration_s"] = float(len(sp.P[0]) * HOP / SR)
    # stereo
    lvl = [_mean(sp.frame_db[e][mask]) for e in ears]
    f[f"{prefix}ear_L_db"], f[f"{prefix}ear_R_db"] = lvl
    f[f"{prefix}ear_abs_diff_db"] = abs(lvl[0] - lvl[1])
    f[f"{prefix}better_ear_db"], f[f"{prefix}worse_ear_db"] = _better_worse(sp, mask)
    for i, v in enumerate(ild_bands(sp, mask)):
        f[f"{prefix}ild_b{i}"] = v
    for i, v in enumerate(coherence_bands(sp, mask)):
        f[f"{prefix}coh_b{i}"] = v
    return f


def _better_worse(sp: Spec, mask: np.ndarray) -> tuple[float, float]:
    """Ears ranked by mean high-band dB over active frames (higher = better); returns (better, worse) levels."""
    lv = [_mean(sp.band_db[e][mask][:, HIGH_BANDS]) for e in (0, 1)]
    if np.isnan(lv).any():
        return float("nan"), float("nan")
    return max(lv), min(lv)


def mel_group(s1: Spec, s2: Spec, mask: np.ndarray) -> dict[str, float]:
    """Audio1 - Audio2 Mel-spectral differences, ear-averaged. Differences are in dB (negative = Audio1 attenuated)."""
    f: dict[str, float] = {}
    ears = (0, 1)
    d = [s1.band_db[e] - s2.band_db[e] for e in ears]
    for b in range(N_BAND):
        dv = [x[mask, b] for x in d]
        f[f"mel_band{b:02d}_dmean"] = _mean([_mean(v) for v in dv])
        f[f"mel_band{b:02d}_dstd"] = _mean([_std(v) for v in dv])
        qq = [_q(v, (0.1, 0.9)) for v in dv]
        f[f"mel_band{b:02d}_dq10"] = _mean([q[0] for q in qq])
        f[f"mel_band{b:02d}_dq90"] = _mean([q[1] for q in qq])
        f[f"mel_band{b:02d}_corr"] = _mean([_corr(s1.band_db[e][mask, b], s2.band_db[e][mask, b]) for e in ears])
        e1 = [s1.band[e][mask, b].sum() for e in ears]
        e2 = [s2.band[e][mask, b].sum() for e in ears]
        f[f"mel_band{b:02d}_eratio_db"] = 10 * np.log10((sum(e1) + EPS) / (sum(e2) + EPS))
    sh1 = [spectral_shape(s1.P[e], mask) for e in ears]
    sh2 = [spectral_shape(s2.P[e], mask) for e in ears]
    for key in ("centroid", "rolloff", "flatness", "flux"):
        f[f"mel_spec_{key}_dmean"] = _mean([_mean(a[key]) - _mean(b[key]) for a, b in zip(sh1, sh2)])
    for key in ("centroid", "rolloff", "flux"):
        f[f"mel_spec_{key}_framecorr"] = _mean([_corr(a[key], b[key]) for a, b in zip(sh1, sh2)])
    # global attenuation summaries
    dm = np.array([[_mean(d[e][mask, b]) for b in range(N_BAND)] for e in ears]).mean(0)
    f["mel_atten_mean_db"] = _mean(dm)
    f["mel_atten_low_db"] = _mean(dm[:8])
    f["mel_atten_high_db"] = _mean(dm[8:])
    f["mel_atten_slope_db"] = f["mel_atten_high_db"] - f["mel_atten_low_db"]
    f["mel_atten_top4_db"] = _mean(dm[12:])
    f["mel_frac_bands_below_m6db"] = float((dm < -6).mean())
    f["mel_full_matrix_corr"] = _mean([_corr(s1.band_db[e][mask].ravel(), s2.band_db[e][mask].ravel()) for e in ears])
    return f


def env_group(s1: Spec, s2: Spec, mask: np.ndarray, al: dict, n1: int, n2: int) -> dict[str, float]:
    """Temporal-envelope differences and alignment-quality diagnostics (stereo frame level)."""
    f: dict[str, float] = {}
    e1, e2 = frame_env_db(s1), frame_env_db(s2)
    d = (e1 - e2)[mask]
    f["env_d_mean"], f["env_d_std"] = _mean(d), _std(d)
    for q, v in zip(QS, _q(d)):
        f[f"env_d_q{int(q * 100):02d}"] = float(v)
    f["env_corr_db"] = _corr(e1[mask], e2[mask])
    f["env_corr_lin"] = _corr(10 ** (e1[mask] / 20), 10 ** (e2[mask] / 20))
    for thr in (3.0, 6.0, 10.0):
        f[f"env_atten_frac_gt{int(thr)}db"] = float((d < -thr).mean()) if d.size else np.nan
    if d.size >= 20:  # local (~230 ms) attenuation
        w = 20
        cs = np.cumsum(np.insert(d, 0, 0.0))
        loc = (cs[w:] - cs[:-w]) / w
        f["env_local_atten_min_db"], f["env_local_atten_q10_db"], f["env_local_atten_max_db"] = float(loc.min()), float(np.quantile(loc, 0.1)), float(loc.max())
    else:
        f["env_local_atten_min_db"] = f["env_local_atten_q10_db"] = f["env_local_atten_max_db"] = np.nan
    f["env_variability_d"] = (_std(np.diff(e1)) - _std(np.diff(e2))) if e1.size > 2 else np.nan
    f["env_crest_d_db"] = float((e1.max() - e1.mean()) - (e2.max() - e2.mean())) if e1.size else np.nan
    m1, m2 = modulation_bands(e1), modulation_bands(e2)
    for (lo, hi), a, b in zip(MOD_EDGES, m1, m2):
        f[f"env_mod_{int(lo)}_{int(hi)}hz_d"] = a - b
    f["env_mod_corr"] = _corr(np.abs(np.fft.rfft(np.hanning(len(e1)) * (10 ** (e1 / 20) - (10 ** (e1 / 20)).mean())))[:200], np.abs(np.fft.rfft(np.hanning(len(e2)) * (10 ** (e2 / 20) - (10 ** (e2 / 20)).mean())))[:200]) if len(e1) >= 32 else np.nan
    # alignment quality
    f["al_lag_ms"] = al["lag"] / SR * 1000.0
    f["al_abs_lag_ms"] = abs(f["al_lag_ms"])
    f["al_peak_corr"], f["al_sidelobe_corr"] = al["peak"], al["sidelobe"]
    f["al_peak_minus_sidelobe"] = al["peak"] - al["sidelobe"] if np.isfinite(al["sidelobe"]) else np.nan
    f["al_overlap_frac"] = al["overlap"] / max(n1, 1)
    f["al_len_diff_ms"] = (n1 - n2) / SR * 1000.0
    f["al_len_ratio"] = n1 / max(n2, 1)
    f["al_identical"] = float(al["identical"])
    f["al_wave_corr"] = al["wave_corr"]
    f["al_polarity_inverted"] = float(al["wave_corr"] < 0) if np.isfinite(al["wave_corr"]) else np.nan
    return f


def stereo_group(s1: Spec, s2: Spec, mask: np.ndarray) -> dict[str, float]:
    """Stereo / better-ear differences."""
    f: dict[str, float] = {}
    d = [s1.band_db[e] - s2.band_db[e] for e in (0, 1)]
    atten = [_mean(d[e][mask][:, HIGH_BANDS]) for e in (0, 1)]  # larger (less negative) = less attenuated = better ear
    for e, name in enumerate("LR"):
        f[f"ste_{name}_atten_db"] = _mean(d[e][mask])
        f[f"ste_{name}_atten_high_db"] = atten[e]
        f[f"ste_{name}_level_a1_db"] = _mean(s1.frame_db[e][mask])
        f[f"ste_{name}_level_a2_db"] = _mean(s2.frame_db[e][mask])
    f["ste_atten_abs_diff_db"] = abs(f["ste_L_atten_db"] - f["ste_R_atten_db"])
    f["ste_atten_high_abs_diff_db"] = abs(atten[0] - atten[1]) if not np.isnan(atten).any() else np.nan
    f["ste_a1_L_minus_R_lvl_db"] = f["ste_L_level_a1_db"] - f["ste_R_level_a1_db"]
    if np.isnan(atten).any():
        better = worse = None
    else:
        better, worse = (0, 1) if atten[0] >= atten[1] else (1, 0)
    f["ste_better_is_left"] = float(better == 0) if better is not None else np.nan
    for role, e in (("better", better), ("worse", worse)):
        if e is None:
            for b in range(N_BAND):
                f[f"ste_{role}_band{b:02d}_dmean"] = np.nan
            for k in ("dmean", "dstd", "corr", "centroid_d", "rolloff_d", "env_corr", "a1_level_db"):
                f[f"ste_{role}_{k}"] = np.nan
            continue
        for b in range(N_BAND):
            f[f"ste_{role}_band{b:02d}_dmean"] = _mean(d[e][mask, b])
        f[f"ste_{role}_dmean"] = _mean(d[e][mask])
        f[f"ste_{role}_dstd"] = _std(d[e][mask])
        f[f"ste_{role}_corr"] = _corr(s1.band_db[e][mask].ravel(), s2.band_db[e][mask].ravel())
        a, b_ = spectral_shape(s1.P[e], mask), spectral_shape(s2.P[e], mask)
        f[f"ste_{role}_centroid_d"] = _mean(a["centroid"]) - _mean(b_["centroid"])
        f[f"ste_{role}_rolloff_d"] = _mean(a["rolloff"]) - _mean(b_["rolloff"])
        f[f"ste_{role}_env_corr"] = _corr(s1.frame_db[e][mask], s2.frame_db[e][mask])
        f[f"ste_{role}_a1_level_db"] = _mean(s1.frame_db[e][mask])
    i1, i2 = ild_bands(s1, mask), ild_bands(s2, mask)
    c1, c2 = coherence_bands(s1, mask), coherence_bands(s2, mask)
    for i in range(4):
        f[f"ste_ild_d_b{i}"] = i1[i] - i2[i]
        f[f"ste_coh_d_b{i}"] = c1[i] - c2[i]
    return f


def severity_group(severity: str) -> dict[str, float]:
    return {f"sev_{s.lower().replace(' ', '_')}": float(severity == s) for s in SEVERITIES}


def pair_features(a1: np.ndarray, a2: np.ndarray, severity: str) -> dict[str, float]:
    """All features of one pair of stereo recordings (samples, 2)."""
    al = align(a1, a2)
    if al["overlap"] < N_FFT:
        raise ValueError(f"only {al['overlap']} aligned samples")
    s1, s2 = Spec(al["a1"]), Spec(al["a2"])
    mask = s2.active()                                                  # active frames follow the unprocessed recording
    groups = (single_group("a1_", s1), single_group("a2_", s2), mel_group(s1, s2, mask),
              env_group(s1, s2, mask, al, len(a1), len(a2)), stereo_group(s1, s2, mask), severity_group(severity))
    return {name: float(value) for group in groups for name, value in group.items()}


def features(signal: Signal) -> dict[str, float]:
    with threadpool_limits(1):                                          # float32 matrix products depend on the thread count
        values = pair_features(read_stereo(signal.audio1, SR)[0], read_stereo(signal.audio2, SR)[0], signal.hearing_loss)
    return {f"d1__{name}": value for name, value in values.items()}


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_degradation").is_file():
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(features, work.signals()))
    save_group(work, "audio_degradation", model_columns("d1__"), rows)


if __name__ == "__main__":
    main()
