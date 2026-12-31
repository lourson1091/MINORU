"""Quality predicted without a reference: DNSMOS (CPU), UTMOS and NISQA (GPU), for each ear (env: main).

a1 = audio1, a2 = audio2, vocal_a2 = the audio2 vocal stem.

Reads  WORK/inputs.json, WORK/stems/audio2/<id>/vocals.flac and the third-party models of paths.json
       (dnsmos_onnx, quality_runtime = onnxruntime, speechmos, utmos_weight, nisqa)
Writes WORK/clip_features/audio_predicted_quality.npz   columns aq_{dnsmos,utmos,nisqa}[_extra]::
       WORK/clip_features/nisqa/   input lists and results of NISQA
"""
from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from clip_features.asr_acoustic import RATE, load
from clip_features.audio_common import group_path, model_columns, save_group
from shared.workdir import Work, parse_work

SOURCES = ("a1", "a2", "vocal_a2")
NISQA_NAMES = ("mos", "noi", "dis", "col", "loud")
NISQA_FILES, NISQA_BATCH = 256, 8                               # files per NISQA process, per batch
NISQA_GRACE_SECONDS, NISQA_LIMIT_SECONDS = 30, 3600


def paths(work: Work, source: str) -> list[Path]:
    return [{"a1": s.audio1, "a2": s.audio2, "vocal_a2": work.stem("audio2", s.signal_id)}[source] for s in work.signals()]


def group(source: str, metric: str) -> str:
    return f"aq_{metric}::" if source == "a1" else f"aq_{metric}_extra::"


class Dnsmos:
    def __init__(self, work: Work) -> None:
        sys.path.insert(0, str(work.third_party("quality_runtime")))
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(work.third_party("dnsmos_onnx")), sess_options=options,
                                                    providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]

    def __call__(self, wave: np.ndarray) -> dict[str, float]:
        """Mean over zero-padded segments of the length the model expects."""
        if wave.size < RATE // 4:
            return dict.fromkeys(("sig", "bak", "ovrl"), math.nan)
        length = self.input.shape[1] if len(self.input.shape) == 2 and isinstance(self.input.shape[1], int) else wave.size
        segments = np.zeros((max(1, math.ceil(wave.size / length)), length), dtype=np.float32)
        segments.reshape(-1)[:wave.size] = wave
        outputs = self.session.run(None, {self.input.name: segments})
        if len(outputs) >= 3:
            values = [np.asarray(x, dtype=float).mean() for x in outputs[:3]]
        else:
            values = np.atleast_2d(np.asarray(outputs[0], dtype=float)).mean(axis=0)[:3]
        return dict(zip(("sig", "bak", "ovrl"), map(float, values), strict=True))


def load_utmos(work: Work):
    import torch

    model = torch.hub.load(str(work.third_party("speechmos")), "utmos22_strong", source="local", pretrained=False)
    model.load_state_dict(torch.load(work.third_party("utmos_weight"), map_location="cpu", weights_only=True))
    model.eval().to("cuda")

    def score(wave: np.ndarray) -> float:
        with torch.inference_mode():
            return float(model(torch.from_numpy(wave).unsqueeze(0).to("cuda"), RATE).cpu().reshape(-1)[0])

    return score


def nisqa_process(work: Work, files: list[Path], channel: int, directory: Path) -> np.ndarray:
    """(files, 5) predictions of one run of the NISQA command line."""
    repo, result = work.third_party("nisqa"), directory / "NISQA_results.csv"
    columns = [f"{name}_pred" for name in NISQA_NAMES]

    def read() -> np.ndarray | None:
        try:
            values = pd.read_csv(result)[columns].to_numpy(float)
        except (OSError, KeyError, ValueError):
            return None
        return values if len(values) == len(files) and np.isfinite(values).all() else None

    if read() is None:
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"filepath": files}).to_csv(directory / "files.csv", index=False)
        process = subprocess.Popen([
            sys.executable, str(repo / "run_predict.py"), "--mode", "predict_csv", "--pretrained_model",
            str(repo / "weights" / "nisqa.tar"), "--data_dir", str(directory), "--csv_file", "files.csv", "--csv_deg", "filepath",
            "--num_workers", "0", "--bs", str(NISQA_BATCH), "--ms_channel", str(channel), "--output_dir", str(directory)], cwd=repo)
        started = time.time()
        try:
            # NISQA sometimes does not exit after writing its results: stop waiting once the file is complete and stable
            while process.poll() is None:
                if read() is not None and time.time() - result.stat().st_mtime >= NISQA_GRACE_SECONDS:
                    break
                if time.time() - started > NISQA_LIMIT_SECONDS:
                    raise TimeoutError(f"NISQA did not finish: {directory}")
                time.sleep(1)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode > 0:
            raise RuntimeError(f"NISQA failed with exit code {process.returncode}: {directory}")
    values = read()
    if values is None:
        raise RuntimeError(f"NISQA wrote no complete result: {directory}")
    return values


def nisqa(work: Work, source: str, channel: int) -> np.ndarray:
    """(signals, 5). Signals that share an Audio2 recording are scored once, which also decides who shares a batch."""
    files, rows = paths(work, source), []
    first: dict[str, int] = {}
    for row, signal in enumerate(work.signals()):
        key = signal.signal_id if source == "a1" else hashlib.sha256(signal.audio2.read_bytes()).hexdigest()
        rows.append(first.setdefault(key, row))
    unique = list(first.values())
    parts = [nisqa_process(work, [files[row] for row in unique[start:start + NISQA_FILES]], channel,
                           work.dir("clip_features", "nisqa") / f"{source}_channel{channel}_{start:06d}")
             for start in range(0, len(unique), NISQA_FILES)]
    position = {row: i for i, row in enumerate(unique)}
    return np.concatenate(parts)[[position[row] for row in rows]]


def main() -> None:
    work = parse_work(__doc__).work
    if group_path(work, "audio_predicted_quality").is_file():
        return
    rows: list[dict[str, float]] = [{} for _ in work.signals()]
    for source in SOURCES:
        for channel, ear in enumerate("lr"):
            for row, values in zip(rows, nisqa(work, source, channel)):
                row.update({f"{group(source, 'nisqa')}nisqa_{source}_{ear}_{name}_proxy": v for name, v in zip(NISQA_NAMES, values)})
    dnsmos, utmos = Dnsmos(work), load_utmos(work)
    for source in SOURCES:
        for row, path in zip(rows, paths(work, source)):
            for wave, ear in zip(load(path)[0], "lr"):
                row.update({f"{group(source, 'dnsmos')}dns_{source}_{ear}_{k}": v for k, v in dnsmos(wave).items()})
                row[f"{group(source, 'utmos')}utmos_{source}_{ear}_proxy"] = utmos(np.ascontiguousarray(wave))
    names = model_columns(*(f"aq_{metric}{extra}::" for metric in ("nisqa", "dnsmos", "utmos") for extra in ("", "_extra")))
    save_group(work, "audio_predicted_quality", names, rows)


if __name__ == "__main__":
    main()
