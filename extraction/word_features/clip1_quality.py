"""Signal-quality scores of the CLIP1 system Stereo Chorus of Whispers for each ear of Audio1 (env: main, CPU).

STOI, eSTOI and PESQ against the mono mix of Audio2, and DNSMOS of Audio1, computed with the functions of that system.

Writes WORK/word_features/clip1/quality.json:
  {signal_id: {"left" | "right": {stoi, estoi, pesq, dns_sig, dns_bak, dns_ovrl}}}   (null when a metric failed)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from shared.workdir import Signal, Work, parse_work
from speech.common import write_json
from word_features.sources import EARS, use_clip1_code


def score(metrics, dnsmos, signal: Signal) -> dict:
    rate = metrics.TARGET_SAMPLE_RATE
    degraded = metrics.load_audio_poly(Path(signal.audio1))
    reference = metrics.load_audio_poly(Path(signal.audio2))
    length = min(degraded.shape[-1], reference.shape[-1])
    clean = np.ascontiguousarray(reference[:, :length].mean(axis=0), dtype=np.float32)
    resampled = metrics.load_audio_resample(Path(signal.audio1))  # DNSMOS uses another resampler
    result = {}
    for index, ear in enumerate(EARS):
        row = dict.fromkeys(metrics.QUALITY_COLUMNS + metrics.DNS_COLUMNS)
        if length >= metrics.MIN_REQUIRED_SAMPLES:
            processed = np.ascontiguousarray(degraded[index, :length], dtype=np.float32)
            row["stoi"] = metrics._safe_stoi(clean, processed, rate)
            row["estoi"] = metrics._safe_stoi(clean, processed, rate, extended=True)
            row["pesq"] = metrics._safe_pesq(clean, processed, rate)
        if resampled[index].shape[-1] >= metrics.MIN_REQUIRED_SAMPLES:
            row["dns_sig"], row["dns_bak"], row["dns_ovrl"] = (float(v) for v in dnsmos(resampled[index]))
        result[ear] = row
    return result


def main() -> None:
    work: Work = parse_work(__doc__).work
    out = work.dir("word_features", "clip1") / "quality.json"
    if out.is_file():
        return
    use_clip1_code(work)
    import compute_metrics

    dnsmos = compute_metrics.DNSMOS(work.third_party("dnsmos_onnx"))
    records = {}
    for count, signal in enumerate(work.signals(), 1):
        records[signal.signal_id] = score(compute_metrics, dnsmos, signal)
        if count % 100 == 0:
            print(f"clip1 quality: {count}", flush=True)
    write_json(out, records)


if __name__ == "__main__":
    main()
