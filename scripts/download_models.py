#!/usr/bin/env python
"""Download the pretrained models listed in models/pretrained.json at their pinned revisions.

    python scripts/download_models.py --prediction-only     # Whisper-small only (enough to score existing features)
    python scripts/download_models.py                       # everything used by feature extraction (about 119 GB)
    python scripts/download_models.py --list
Each model keeps its own license (see the list); several are non-commercial.
"""
import argparse
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "models/pretrained.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prediction-only", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face hub cache (default: the library default)")
    a = ap.parse_args()
    models = json.loads(MANIFEST.read_text())
    if a.prediction_only:
        models = [m for m in models if m["needed_for"].startswith("prediction")]
    for m in models:
        print(f"{m['repo']:42s} {m['size_gb']:7.2f} GB  {m['license']:14s} {m['revision']}")
    print(f"total: {sum(m['size_gb'] for m in models):.1f} GB")
    if a.list:
        return
    from huggingface_hub import snapshot_download

    for m in models:
        snapshot_download(m["repo"], revision=m["revision"], allow_patterns=m["files"], cache_dir=a.cache_dir)


if __name__ == "__main__":
    main()
