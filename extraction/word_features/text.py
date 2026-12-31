"""Lyric / transcript comparison used by the word features (no files are read or written).

Three normalisations and two edit alignments coexist on purpose: the models were trained on features made this way.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

Score = tuple[int, int, int, int, int]  # (edit cost, -hits, substitutions, deletions, insertions)
ZERO: Score = (0, 0, 0, 0, 0)
EDGE: dict[str, Score] = {"hit": (0, -1, 0, 0, 0), "substitution": (1, 0, 1, 0, 0),
                          "deletion": (1, 0, 0, 1, 0), "insertion": (1, 0, 0, 0, 1)}
PREFERENCE = {"hit": 0, "substitution": 1, "deletion": 2, "insertion": 3}


@dataclass
class Alignment:
    status: list[str]          # per reference word: hit | substitution | deletion
    matched: list[int | None]  # per reference word: index of the matched hypothesis word
    ambiguous: list[bool]      # the outcome of the word differs between equally good alignments
    insertions: int


def _add(left: Score, right: Score) -> Score:
    return tuple(a + b for a, b in zip(left, right))


def align_words(reference: list[str], hypothesis: list[str]) -> Alignment:
    """Edit alignment: minimal distance, then most hits. All tied paths are inspected for ambiguity."""
    n, m = len(reference), len(hypothesis)

    def steps(i: int, j: int):
        if i < n and j < m:
            yield i + 1, j + 1, "hit" if reference[i] == hypothesis[j] else "substitution"
        if i < n:
            yield i + 1, j, "deletion"
        if j < m:
            yield i, j + 1, "insertion"

    forward: list[list[Score | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    forward[0][0] = ZERO
    for i in range(n + 1):
        for j in range(m + 1):
            for ni, nj, op in steps(i, j):
                candidate = _add(forward[i][j], EDGE[op])
                if forward[ni][nj] is None or candidate < forward[ni][nj]:
                    forward[ni][nj] = candidate
    optimum = forward[n][m]

    @lru_cache(maxsize=None)
    def backward(i: int, j: int) -> Score:
        if i == n and j == m:
            return ZERO
        return min(_add(EDGE[op], backward(ni, nj)) for ni, nj, op in steps(i, j))

    def optimal(i: int, j: int):
        for ni, nj, op in steps(i, j):
            if _add(_add(forward[i][j], EDGE[op]), backward(ni, nj)) == optimum:
                yield ni, nj, op

    possible: list[set[tuple[str, int | None]]] = [set() for _ in reference]
    for i in range(n + 1):
        for j in range(m + 1):
            for _, _, op in optimal(i, j):
                if op != "insertion":
                    possible[i].add((op, None if op == "deletion" else j))

    status: list[str] = [""] * n
    matched: list[int | None] = [None] * n
    i = j = 0
    while i < n or j < m:
        _, ni, nj, op = min((PREFERENCE[op], ni, nj, op) for ni, nj, op in optimal(i, j))
        if op != "insertion":
            status[i] = op
            matched[i] = None if op == "deletion" else j
        i, j = ni, nj
    return Alignment(status, matched, [len(values) > 1 for values in possible], optimum[4])


def normalize_text(value: object) -> str:
    """NFKD + casefold, runs of [a-z0-9] joined by spaces (apostrophes split words)."""
    text = unicodedata.normalize("NFKD", str(value)).casefold().replace("’", "'")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def edit_operations(reference, hypothesis) -> dict[str, int]:
    """Unit-cost Levenshtein with (substitutions, deletions, insertions) as deterministic tie break."""
    ref, hyp = list(reference), list(hypothesis)
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]  # (distance, S, D, I)
    for i, left in enumerate(ref, 1):
        current = [(i, 0, i, 0)]
        for j, right in enumerate(hyp, 1):
            if left == right:
                current.append(previous[j - 1])
                continue
            d, u, c = previous[j - 1], previous[j], current[j - 1]
            current.append(min((d[0] + 1, d[1] + 1, d[2], d[3]), (u[0] + 1, u[1], u[2] + 1, u[3]),
                               (c[0] + 1, c[1], c[2], c[3] + 1)))
        previous = current
    distance, substitution, deletion, insertion = previous[-1]
    return {"distance": distance, "substitution": substitution, "deletion": deletion, "insertion": insertion,
            "hits": len(ref) - substitution - deletion}
