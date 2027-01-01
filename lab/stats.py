"""Paired comparison of two systems on the same questions."""

from math import comb


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact sign test: how likely is a split this uneven by chance?"""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2**n
    return min(1.0, 2 * tail)
