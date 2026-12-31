#!/usr/bin/env python
"""Fetch the third-party code, small weights and extra packages that feature extraction needs, at pinned versions.

    python scripts/fetch_third_party.py --dest third_party --python /path/to/main-venv/bin/python [--venvs venvs.json]

Writes <dest>/paths.json (used by extraction/extract.py). Each component keeps its own license.
--venvs: JSON {"main": DIR, "qwen3": DIR, "nemo": DIR, "moss": DIR, "ssl": DIR, "heart": DIR} (see envs/).
--hf-hub: Hugging Face hub cache that holds the models of models/pretrained.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

GIT = {  # directory: (url, commit)
    "clarity": ("https://github.com/claritychallenge/clarity.git", "9df6486f"),
    "NISQA": ("https://github.com/gabrielmittag/NISQA.git", "fe84f0f252abec382b24367d5b22498a7ce34dbb"),
    "SpeechMOS": ("https://github.com/tarepan/SpeechMOS.git", "ed25eacbfa42b99156c36ebec67a733b5dbb9b79"),
    "MOSS-Audio": ("https://github.com/OpenMOSS/MOSS-Audio.git", "66326e6e0db34f036c86a76ba005efa4830c69dd"),
    "MiMo-V2.5-ASR": ("https://github.com/XiaomiMiMo/MiMo-V2.5-ASR.git", "210ef16815b187e05ccc38d627af0d61677afe88"),
    "Stereo-Chorus-of-Whispers": ("https://github.com/jinlongbin/Stereo-Chorus-of-Whispers.git", "881d1063b73a3c28ec09aca1bd552e8179ac42ba"),
}
FILES = {  # file: (url, sha256)
    "utmos22_strong_step7459_v1.pt": ("https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt",
                                      "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"),
    "MelBandRoformer.ckpt": ("https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt",
                             "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"),
}
PACKAGES = {  # directory: pip packages installed with --target --no-deps
    "separator_runtime": ["absl-py==2.5.1", "beartype==0.23.1", "einops==0.8.2", "melband-roformer-infer @ git+https://github.com/openmirlab/melband-roformer-infer.git@55e4217935da91aee0f2f7ac44cbad512a3485ac", "ml-collections==1.1.0", "rotary-embedding-torch==0.9.1"],
    "clip1_deps": ["onnxruntime==1.31.0", "jiwer==4.0.0", "inflect==7.5.0", "rapidfuzz==3.14.6", "flatbuffers==25.12.19", "more_itertools==11.1.0", "typeguard==4.6.0",
                   "coloredlogs==15.0.1", "humanfriendly==10.0"],
    "quality_runtime": ["onnxruntime==1.23.2"],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=Path("third_party"))
    ap.add_argument("--python", required=True, help="python of the main environment (used for pip --target)")
    ap.add_argument("--venvs", type=Path)
    ap.add_argument("--hf-hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    a = ap.parse_args()
    dest = a.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in GIT.items():
        if not (dest / name).is_dir():
            partial = dest / f"{name}.partial"          # an interrupted download is started again on the next run
            shutil.rmtree(partial, ignore_errors=True)
            subprocess.run(["git", "clone", url, str(partial)], check=True)
            partial.rename(dest / name)
        subprocess.run(["git", "-C", str(dest / name), "checkout", "--quiet", commit], check=True)
        (dest / name / "COMMIT.txt").write_text(commit + "\n")          # the extraction code records which commit it ran
    for name, (url, digest) in FILES.items():
        path = dest / name
        if not path.is_file():
            partial = dest / f"{name}.partial"
            urllib.request.urlretrieve(url, partial)
            if sha256(partial) != digest:
                raise SystemExit(f"{partial}: SHA-256 mismatch")
            partial.rename(path)
        elif sha256(path) != digest:
            raise SystemExit(f"{path}: SHA-256 mismatch; delete the file and run this script again")
    for name, packages in PACKAGES.items():
        if not (dest / name).is_dir():          # install into a temporary directory so that a failed install is retried on the next run
            partial = dest / f"{name}.partial"
            shutil.rmtree(partial, ignore_errors=True)
            subprocess.run([a.python, "-m", "pip", "install", "--no-deps", "--target", str(partial), *packages], check=True)
            partial.rename(dest / name)
    paths = {
        "venvs": json.loads(a.venvs.read_text()) if a.venvs else {k: f"/path/to/venv-{k}" for k in ("main", "qwen3", "nemo", "moss", "ssl", "heart")},
        "hf_hub": str(a.hf_hub.expanduser().resolve()),
        "clarity_source": str(dest / "clarity/clarity"),
        "separator_runtime": str(dest / "separator_runtime"),
        "separator_checkpoint": str(dest / "MelBandRoformer.ckpt"),
        "clip1_deps": str(dest / "clip1_deps"),
        "clip1_checkpoints": str(dest / "Stereo-Chorus-of-Whispers/checkpoints"),
        "dnsmos_onnx": str(dest / "Stereo-Chorus-of-Whispers/sig_bak_ovr.onnx"),
        "quality_runtime": str(dest / "quality_runtime"),
        "nisqa": str(dest / "NISQA"),
        "speechmos": str(dest / "SpeechMOS"),
        "utmos_weight": str(dest / "utmos22_strong_step7459_v1.pt"),
        "mimo_repo": str(dest / "MiMo-V2.5-ASR"),
        "moss_audio_repo": str(dest / "MOSS-Audio"),
    }
    (dest / "paths.json").write_text(json.dumps(paths, indent=2) + "\n")
    print(f"wrote {dest / 'paths.json'}")


if __name__ == "__main__":
    main()
