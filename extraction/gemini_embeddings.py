"""Optional step: Gemini Embedding 2 features (run by `extract.py --gemini on`).

Embeds Audio1, the separated vocals of Audio2 and the lyrics, one request each. The API key is read from the environment variable GEMINI_API_KEY.

Reads  DIR/inputs.json, DIR/stems/audio2/<id>/vocals.flac
Writes DIR/gemini/cache/{a1,v,t}/*.npy       one file per finished request; a repeated run sends only the missing ones
       DIR/gemini/{a1,v,t,avail,sc,sc_avail}.npy, DIR/gemini/clip.npz   only when every embedding is there
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

from shared.workdir import Signal, Work, parse_work, save_array

KEY_ENV = "GEMINI_API_KEY"
MODEL = "models/gemini-embedding-2"
URL = f"https://generativelanguage.googleapis.com/v1beta/{MODEL}:embedContent"
DIM = 768
MAX_SECONDS, MAX_BYTES = 180, 18_000_000      # limits of one request (audio length, base64 payload)
WORKERS = 4
RETRY_STATUS = {429, 500, 502, 503, 504}
DELAYS = (2, 4, 8, 16, 32, 64)
CLIP_COLUMNS = ("g1__dproj_lyrics", "g1__a1_perp_norm", "g1__v_perp_norm", "g1__cos_perp_a1_v")


class GeminiError(RuntimeError):
    pass


def wav_bytes(path: Path) -> bytes:
    """16-bit PCM WAV with the sample rate and channels of the file."""
    audio, rate = sf.read(path, dtype="float64", always_2d=True)
    if not len(audio) or len(audio) / rate > MAX_SECONDS:
        raise GeminiError(f"{path}: {len(audio) / rate:.1f} s of audio; the API accepts up to {MAX_SECONDS} s")
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    if buffer.tell() * 4 / 3 > MAX_BYTES:
        raise GeminiError(f"{path}: too large for one request")
    return buffer.getvalue()


def request_body(source: Path | str) -> dict:
    """An audio file (Path) or lyrics (str)."""
    if isinstance(source, Path):
        part = {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav_bytes(source)).decode("ascii")}}
    else:
        part = {"text": source}
    return {"model": MODEL, "content": {"parts": [part]}, "output_dimensionality": DIM}


def post(body: dict, key: str) -> dict:
    """One request; rate limits, server errors and network errors are retried."""
    request = urllib.request.Request(URL, json.dumps(body).encode("utf-8"), {"x-goog-api-key": key, "Content-Type": "application/json"})
    for delay in (*DELAYS, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            message = f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:300]}"
            if error.code not in RETRY_STATUS:
                raise GeminiError(message.replace(key, "<key>")) from None
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
            message = f"{type(error).__name__}: {error}"
        if delay is not None:
            time.sleep(delay)
    raise GeminiError(f"gave up after {len(DELAYS) + 1} attempts: {message}".replace(key, "<key>"))


def embedding(response: dict) -> np.ndarray:
    """The L2-normalized vector of a response."""
    values = np.asarray((response.get("embedding") or {}).get("values", []), dtype=np.float32).astype(np.float64)
    norm = np.linalg.norm(values)
    if values.shape != (DIM,) or not np.isfinite(norm) or norm == 0:
        raise GeminiError(f"unexpected response (shape {values.shape}, keys {sorted(response)})")
    return (values / norm).astype(np.float32)


def sources(work: Work, s: Signal) -> dict[str, tuple[Path, Path | str]]:
    """{array name: (cache file, what is sent)}. Signals with the same lyrics share one request."""
    cache = work.root / "gemini/cache"
    return {"a1": (cache / f"a1/{s.signal_id}.npy", s.audio1),
            "v": (cache / f"v/{s.signal_id}.npy", work.stem("audio2", s.signal_id)),
            "t": (cache / f"t/{hashlib.sha256(s.prompt.encode('utf-8')).hexdigest()}.npy", s.prompt)}


def fetch(todo: dict[Path, Path | str], key: str) -> None:
    def one(path: Path, source: Path | str) -> None:
        save_array(path, embedding(post(request_body(source), key)))

    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(one, path, source) for path, source in todo.items()]
        try:
            for done, job in enumerate(as_completed(jobs), 1):
                job.result()
                if done % 100 == 0 or done == len(jobs):
                    print(f"  {done}/{len(jobs)} requests", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)      # do not send the remaining requests
            raise


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def dot(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.einsum("nd,nd->n", x, y)


def scalars(a1: np.ndarray, v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """cos(Audio1, vocals), cos(Audio1, lyrics), cos(vocals, lyrics), and the last minus the second."""
    a1, v, t = (x.astype(np.float64) for x in (a1, v, t))
    a1_t, v_t = dot(a1, t), dot(v, t)
    return np.stack([dot(a1, v), a1_t, v_t, v_t - a1_t], axis=1).astype(np.float32)


def clip_columns(a1: np.ndarray, v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """CLIP_COLUMNS: the difference of Audio1 and vocals along the lyrics, and what is left of both after removing the lyrics direction."""
    a1, v, t = (x.astype(np.float64) for x in (a1, v, t))
    t = unit(t)
    a1_rest, v_rest = a1 - dot(a1, t)[:, None] * t, v - dot(v, t)[:, None] * t
    return np.stack([dot(a1 - v, t), np.linalg.norm(a1_rest, axis=1), np.linalg.norm(v_rest, axis=1), dot(unit(a1_rest), unit(v_rest))], axis=1).astype(np.float32)


def main() -> None:
    work: Work = parse_work(__doc__).work
    signals, out = work.signals(), work.dir("gemini")
    for name in ("a1", "v", "t"):
        work.dir("gemini", "cache", name)
    files = [sources(work, s) for s in signals]
    todo = {path: source for f in files for path, source in f.values() if not path.is_file()}
    print(f"gemini: {len(todo)} requests to send, {len({p for f in files for p, _ in f.values()}) - len(todo)} already done", flush=True)
    if todo:
        key = os.environ.get(KEY_ENV, "").strip()
        if not key:
            raise SystemExit(f"set the environment variable {KEY_ENV}")
        try:
            fetch(todo, key)
        except GeminiError as error:
            raise SystemExit(f"Gemini API: {error}") from None
    arrays = {name: np.stack([np.load(f[name][0]) for f in files]) for name in ("a1", "v", "t")}
    n = len(signals)
    np.savez(out / "clip.npz", names=np.array(CLIP_COLUMNS), x=clip_columns(**arrays))
    for name, values in {**arrays, "sc": scalars(**arrays), "sc_avail": np.ones((n, 4), np.float32), "avail": np.ones((n, 3), np.float32)}.items():
        save_array(out / f"{name}.npy", values)                 # avail.npy last: bundle.py takes it as the sign that all files are there
    print(f"gemini: {n} signals -> {out}")


if __name__ == "__main__":
    main()
