#!/usr/bin/env python
"""Download the trained MINORU weights (about 3 GB) at a pinned revision and check their SHA-256.

    python scripts/download_weights.py                  # into weights/
    python scripts/download_weights.py --check-only     # check files that are already there
The weights are CC BY-NC 4.0 (non-commercial use only). Files that are already complete are not downloaded again.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "lourson1091/MINORU"
REVISION = "ba2f48c308e9b59baf06529d0c49f3d473b420eb"
CHECKSUMS = ROOT / "models/weights.sha256"


def checksums() -> dict[str, str]:
    """Relative path -> SHA-256."""
    rows = (line.split(maxsplit=1) for line in CHECKSUMS.read_text(encoding="utf-8").splitlines())
    return {name: digest for digest, name in rows}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def problems(directory: Path, expected: dict[str, str]) -> list[str]:
    found = []
    for name, digest in expected.items():
        path = directory / name
        if not path.is_file():
            found.append(f"missing: {path}")
        elif sha256(path) != digest:
            found.append(f"SHA-256 mismatch: {path}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=ROOT / "weights")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    expected = checksums()
    if not a.check_only:
        from huggingface_hub import snapshot_download

        snapshot_download(REPO_ID, revision=REVISION, local_dir=a.dest, allow_patterns=list(expected))
    bad = problems(a.dest, expected)
    if bad:
        raise SystemExit("\n".join(bad))
    print(f"{len(expected)} files in {a.dest} are complete")


if __name__ == "__main__":
    main()
