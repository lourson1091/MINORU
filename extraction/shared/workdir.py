"""The work directory: the inputs of a run and where each step writes.

    WORK/inputs.json   [{signal_id, prompt, hearing_loss, n_words, audio1, audio2}]  audio1 = hearing-loss simulated, audio2 = unprocessed
    WORK/paths.json    virtual environments, Hugging Face cache, third-party code (written by scripts/fetch_third_party.py)
    WORK/<step>/       outputs of a step
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

SEVERITIES = ("No Loss", "Mild", "Moderate")
REPO = Path(__file__).resolve().parents[2]
RESOURCES = Path(__file__).resolve().parents[1] / "resources"


@dataclass(frozen=True)
class Signal:
    signal_id: str
    prompt: str
    hearing_loss: str
    audio1: Path
    audio2: Path

    @property
    def words(self) -> list[str]:
        return self.prompt.split()

    @property
    def n_words(self) -> int:
        return len(self.words)


class Work:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()

    def signals(self) -> list[Signal]:
        rows = json.loads((self.root / "inputs.json").read_text(encoding="utf-8"))
        return [Signal(r["signal_id"], r["prompt"], r["hearing_loss"], Path(r["audio1"]), Path(r["audio2"])) for r in rows]

    def dir(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def stem(self, source: str, signal_id: str, kind: str = "vocals") -> Path:
        """Stem of ``audio1`` (32-bit float WAV) or ``audio2`` (24-bit FLAC); kind = vocals / instrumental."""
        return self.root / "stems" / source / signal_id / f"{kind}.{'wav' if source == 'audio1' else 'flac'}"

    def paths(self) -> dict:
        return json.loads((self.root / "paths.json").read_text(encoding="utf-8"))

    def third_party(self, key: str) -> Path:
        return Path(self.paths()[key])


def save_array(path: Path, values) -> None:
    """np.save that never leaves a partial file under the final name (existing files are taken as finished)."""
    import numpy as np                                      # extract.py imports this module with any Python

    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values)
    temporary.replace(path)


def pretrained() -> dict[str, str]:
    """{Hugging Face repo id: pinned revision} from models/pretrained.json."""
    return {m["repo"]: m["revision"] for m in json.loads((REPO / "models/pretrained.json").read_text(encoding="utf-8"))}


def parse_work(description: str, **extra: dict) -> argparse.Namespace:
    """Command line shared by every step: --work DIR (plus the keyword arguments, passed to add_argument)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--work", type=Work, required=True)
    for name, spec in extra.items():
        ap.add_argument(f"--{name.replace('_', '-')}", **spec)
    return ap.parse_args()
