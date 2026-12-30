"""Baseline and optimized similarity primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy import sparse


def levenshtein_distance_naive(left: str, right: str) -> int:
    """Classic dynamic program with a rolling row (O(m*n) time, O(n) space)."""
    if len(left) < len(right):
        left, right = right, left
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, 1):
        current = [row]
        for column, right_char in enumerate(right, 1):
            insert_or_delete = min(current[column - 1] + 1, previous[column] + 1)
            replace = previous[column - 1] + (left_char != right_char)
            current.append(min(insert_or_delete, replace))
        previous = current
    return previous[-1]


def levenshtein_distance_fast(left: str, right: str) -> int:
    """Bit-parallel/C++ implementation from RapidFuzz, same edit-distance definition."""
    return int(Levenshtein.distance(left, right))


def edit_similarity_from_distance(distance: int, left: str, right: str) -> float:
    longest = max(len(left), len(right))
    return 1.0 if longest == 0 else 1.0 - distance / longest


def character_bigrams(text: str) -> frozenset[str]:
    """Return distinct adjacent character pairs from already normalized text."""
    if len(text) < 2:
        return frozenset({text}) if text else frozenset()
    return frozenset(text[index:index + 2] for index in range(len(text) - 1))


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Set overlap, with identical empty sets defined as fully similar."""
    overlap = len(left & right)
    union_size = len(left) + len(right) - overlap
    return overlap / union_size if union_size else 1.0


def cosine_dense_naive(left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray) -> float:
    """Readable scalar cosine calculation; norms are intentionally not cached."""
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        a = float(a)
        b = float(b)
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def cosine_matrix_sparse(matrix: sparse.csr_matrix) -> np.ndarray:
    """All cosine similarities via one sparse matrix product on L2-normalized rows."""
    matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    result = (matrix @ matrix.T).toarray()
    return np.clip(result, 0.0, 1.0)


def pair_indices(size: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(size, k=1)
