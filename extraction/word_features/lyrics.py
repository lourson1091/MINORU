"""Per-word features of the lyrics themselves and of the listener's severity.

Reads resources/train_word_counts.json and the CMU pronouncing dictionary of PocketSphinx (paths.json ``cmudict``;
default: the location of the Debian package ``pocketsphinx-en-us``).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from shared.workdir import RESOURCES, SEVERITIES, Signal, Work

HASH_BUCKETS = 4096
CMUDICT = Path("/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict")


def phoneme_counts(path: Path) -> dict[str, int]:
    """Number of phonemes of the first pronunciation of every dictionary word."""
    counts: dict[str, int] = {}
    with path.open(errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2 or parts[0].startswith("#"):
                continue
            counts.setdefault(parts[0].lower().split("(", 1)[0], len(parts) - 1)
    return counts


def word_hash(word: str) -> int:
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % HASH_BUCKETS


class Lexicon:
    def __init__(self, work: Work) -> None:
        self.frequency = json.loads((RESOURCES / "train_word_counts.json").read_text(encoding="utf-8"))
        self.phonemes = phoneme_counts(Path(work.paths().get("cmudict", CMUDICT)))

    def rows(self, signal: Signal) -> list[dict]:
        words = signal.words
        totals = Counter(words)
        seen: defaultdict[str, int] = defaultdict(int)
        severity = {f"severity_{name.lower().replace(' ', '_')}": float(signal.hearing_loss == name)
                    for name in SEVERITIES}
        rows = []
        for index, word in enumerate(words):
            seen[word] += 1
            letters = [char for char in word if char.isalpha()]
            vowels = sum(char in "aeiouy" for char in letters)
            rows.append({
                "n_words": len(words),
                "word_occurrence": seen[word],
                "word_total_occurrences": totals[word],
                "word_is_repeated": float(totals[word] > 1),
                "word_position": index / max(len(words) - 1, 1),
                "word_position_from_end": (len(words) - 1 - index) / max(len(words) - 1, 1),
                "word_is_first": float(index == 0),
                "word_is_last": float(index == len(words) - 1),
                "word_length": len(word),
                "word_vowel_count": vowels,
                "word_consonant_count": len(letters) - vowels,
                "word_train_frequency": int(self.frequency.get(word, 0)),
                "word_train_log_frequency": float(np.log1p(self.frequency.get(word, 0))),
                "word_phoneme_count": int(self.phonemes.get(word, -1)),
                "word_phoneme_known": float(word in self.phonemes),
                "word_hash": word_hash(word),
                **severity,
            })
        return rows
