"""Checks of the weight list and its verification; nothing is downloaded."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import download_weights  # noqa: E402


def test_list_has_every_component():
    names = download_weights.checksums()
    assert all(len(digest) == 64 for digest in names.values())
    for mode in ("gemini", "no_gemini"):
        assert {f"word/{mode}/fold{k}/seed{s}.safetensors" for k in range(5) for s in (42, 43, 44)} <= set(names)
        assert {f"clip/{mode}/lgbm_fold{k}.txt" for k in range(5)} <= set(names)
    assert {f"listener/fold{k}.safetensors" for k in range(5)} <= set(names)


def test_missing_and_damaged_files_are_reported(tmp_path):
    (tmp_path / "good").write_bytes(b"x")
    (tmp_path / "bad").write_bytes(b"y")
    digest = hashlib.sha256(b"x").hexdigest()
    found = download_weights.problems(tmp_path, {"good": digest, "bad": digest, "none": digest})
    assert [line.split(":")[0] for line in found] == ["SHA-256 mismatch", "missing"]
