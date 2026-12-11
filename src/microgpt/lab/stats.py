"""Paired comparisons by hand: an exact sign test and a bootstrap interval for the mean."""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact binomial test: if neither condition were better, each non-tied pair
    would be a coin flip. Returns the chance of a split at least this lopsided."""
    n = better + worse
    if n == 0:
        return 1.0
    tail: float = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_mean_ci(
    values: Sequence[float], seed: int = 13, rounds: int = 10_000, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap: resample the values with replacement many times and take the
    middle ``level`` of the resampled means."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(rounds))
    lo = means[int((1 - level) / 2 * rounds)]
    hi = means[int((1 + level) / 2 * rounds) - 1]
    return lo, hi


@dataclass
class Paired:
    """How condition B compares with condition A on the same items (lower is better)."""

    items: int
    mean_a: float
    mean_b: float
    mean_change: float  # B minus A
    ci_low: float
    ci_high: float
    b_better: int
    b_worse: int
    p_value: float


def compare(a: Sequence[float], b: Sequence[float], seed: int = 13) -> Paired:
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty lists")
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    better = sum(d < 0 for d in diffs)
    worse = sum(d > 0 for d in diffs)
    lo, hi = bootstrap_mean_ci(diffs, seed)
    return Paired(
        items=len(a),
        mean_a=sum(a) / len(a),
        mean_b=sum(b) / len(b),
        mean_change=sum(diffs) / len(diffs),
        ci_low=lo,
        ci_high=hi,
        b_better=better,
        b_worse=worse,
        p_value=sign_test(better, worse),
    )
