from __future__ import annotations
from typing import Sequence
import math
import hashlib
import numpy as np


def paired_bootstrap_mean_ci(
    differences: np.ndarray, samples: int, seed: int, confidence: float = 0.95
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot bootstrap an empty difference vector.")
    if values.size == 1:
        value = float(values[0])
        return (value, value)
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    chunk_size = min(1000, samples)
    for start in range(0, samples, chunk_size):
        stop = min(start + chunk_size, samples)
        indices = rng.integers(0, values.size, size=(stop - start, values.size))
        means[start:stop] = values[indices].mean(axis=1)
    alpha = 1.0 - confidence
    return (float(np.quantile(means, alpha / 2.0)), float(np.quantile(means, 1.0 - alpha / 2.0)))


def wilcoxon_signed_rank(
    differences: Sequence[float], zero_tolerance: float = 1e-12
) -> dict[str, float | int]:
    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    values = values[np.abs(values) > zero_tolerance]
    n = int(values.size)
    if n == 0:
        return {"nonzero_n": 0, "w_plus": 0.0, "z_abs": 0.0, "rank_biserial": 0.0, "p_value": 1.0}
    absolute = np.abs(values)
    order = np.argsort(absolute, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    tie_counts: list[int] = []
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and absolute[order[stop]] == absolute[order[start]]:
            stop += 1
        average_rank = (start + 1 + stop) / 2.0
        ranks[order[start:stop]] = average_rank
        tie_counts.append(stop - start)
        start = stop
    w_plus = float(ranks[values > 0].sum())
    w_minus = float(ranks[values < 0].sum())
    expected = n * (n + 1) / 4.0
    tie_correction = sum((count**3 - count for count in tie_counts)) / 48.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0 - tie_correction
    if variance <= 0.0:
        z_abs = 0.0
        p_value = 1.0
    else:
        z_abs = max(abs(w_plus - expected) - 0.5, 0.0) / math.sqrt(variance)
        p_value = math.erfc(z_abs / math.sqrt(2.0))
    rank_total = w_plus + w_minus
    rank_biserial = (w_plus - w_minus) / rank_total if rank_total else 0.0
    return {
        "nonzero_n": n,
        "w_plus": w_plus,
        "z_abs": float(z_abs),
        "rank_biserial": float(rank_biserial),
        "p_value": float(p_value),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = [min(max(float(value), 0.0), 1.0) for value in p_values]
    count = len(values)
    order = sorted(range(count), key=values.__getitem__)
    adjusted = [1.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        current = min((count - rank) * values[index], 1.0)
        running_max = max(running_max, current)
        adjusted[index] = running_max
    return adjusted


def derived_seed(seed: int, *parts: str) -> int:
    payload = "|".join((str(part) for part in parts)).encode("utf-8")
    suffix = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    return (int(seed) + suffix) % (2**32 - 1)
