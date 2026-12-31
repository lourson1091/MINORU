"""Vocal separation (Mel-Band RoFormer) of Audio1 and Audio2.

Output: WORK/stems/audio1/<id>/{vocals,instrumental}.wav   32-bit float, quality.json computed on these files
        WORK/stems/audio2/<id>/{vocals,instrumental}.flac  24-bit FLAC,  quality.json computed on the stored files
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from shared.audio import read_stereo
from shared.workdir import Signal, Work, parse_work
from separation.quality import separation_quality

MODEL = "melband-roformer-kim-vocals"
RATE = 44100
BATCH = 4


def _validation(mixture: np.ndarray, vocals: np.ndarray, instrumental: np.ndarray, rate: int) -> dict:
    out = {"sample_rate": rate, "duration_seconds": float(len(vocals) / rate), "duration_match_samples": int(len(vocals) - len(mixture)),
           "finite": bool(np.isfinite(vocals).all() and np.isfinite(instrumental).all())}
    for name, x in (("vocals", vocals), ("instrumental", instrumental)):
        out[f"{name}_peak"] = float(np.max(np.abs(x)))
        out[f"{name}_rms"] = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        out[f"{name}_clipping_ratio"] = float(np.mean(np.abs(x) >= 1.0))
        out[f"{name}_silence_ratio"] = float(np.mean(np.abs(x) <= 1e-4))
    return out


def _separate(session, work: Work, source: str, batch: list[Signal]) -> None:
    with tempfile.TemporaryDirectory(dir=work.dir("stems")) as tmp:
        inputs, outputs = Path(tmp) / "inputs", Path(tmp) / "outputs"
        inputs.mkdir()
        outputs.mkdir()
        mixtures = {}
        for i, s in enumerate(batch):
            audio, rate = read_stereo(getattr(s, source), RATE)
            mixtures[f"track_{i:04d}"] = audio
            sf.write(inputs / f"track_{i:04d}.wav", audio, rate, subtype="FLOAT")
        written = session.infer(inputs, store_dir=outputs, verbose=False, output_format="wav_float32")
        stems = {(str(x["track_id"]), str(x["output_id"])): Path(x["output_path"]) for x in written}
        for i, s in enumerate(batch):
            track, mixture = f"track_{i:04d}", mixtures[f"track_{i:04d}"]
            target = work.dir("stems", source, s.signal_id)
            for kind in ("vocals", "instrumental"):
                if source == "audio1":
                    shutil.move(stems[track, kind], work.stem(source, s.signal_id, kind))
                else:
                    audio, rate = read_stereo(stems[track, kind], RATE)
                    sf.write(work.stem(source, s.signal_id, kind), audio, rate, format="FLAC", subtype="PCM_24")
            vocals, _ = read_stereo(work.stem(source, s.signal_id, "vocals"), RATE)
            instrumental, _ = read_stereo(work.stem(source, s.signal_id, "instrumental"), RATE)
            quality = separation_quality(mixture, vocals, instrumental, RATE)
            if source == "audio1":                                      # fields the quality features of Audio1 also carry
                quality.update({"signal_id": s.signal_id, "input_path": str(s.audio1), "vocals_subtype": "FLOAT", "residual_subtype": "FLOAT",
                                "output_sample_rates_match": True, "automatic_normalization_declared": False})
            if source == "audio2":
                quality["validation"] = _validation(mixture, vocals, instrumental, RATE)
                quality["interpretation"] = "Separator-output energy proxy; Audio2 vocals are not ground truth and VAR is not true SNR."
            (target / "quality.tmp").write_text(json.dumps(quality, indent=1) + "\n")
            os.replace(target / "quality.tmp", target / "quality.json")          # written last: marks the stems as complete


def main() -> None:
    args = parse_work(__doc__)
    work: Work = args.work
    runtime, checkpoint = work.third_party("separator_runtime"), work.third_party("separator_checkpoint")
    sys.path.insert(0, str(runtime))
    from mel_band_roformer import MelBandRoformerSession

    models = work.dir("stems", "model")                     # layout expected by the package: <models>/<name>/{checkpoint, config}
    (models / MODEL).mkdir(exist_ok=True)
    for name, source in ((checkpoint.name, checkpoint), ("config_vocals_mel_band_roformer.yaml", Path(__file__).with_name("mel_band_roformer.yaml"))):
        link = models / MODEL / name
        link.unlink(missing_ok=True)                        # made again on every run: the code or the checkpoint may have moved
        link.symlink_to(source)
    pending = {src: [s for s in work.signals() if not (work.root / "stems" / src / s.signal_id / "quality.json").is_file()] for src in ("audio1", "audio2")}
    if not any(pending.values()):
        return
    with MelBandRoformerSession(model_name=MODEL, models_dir=models, device="cuda:0") as session:
        for source, signals in pending.items():
            for start in range(0, len(signals), BATCH):
                _separate(session, work, source, signals[start:start + BATCH])
                print(f"separated {source}: {min(start + BATCH, len(signals))}/{len(signals)}", flush=True)


if __name__ == "__main__":
    main()
