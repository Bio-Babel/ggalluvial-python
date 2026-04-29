"""Lode guidance functions (R source: R/lode-guidance-functions.r).

These functions order the integers ``1..n`` starting at index ``i`` and
control the order in which surrounding axes contribute to lode placement
within strata.  Each function returns a 1-based integer permutation of
``range(1, n+1)`` that begins with ``i``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "lode_zigzag",
    "lode_zagzig",
    "lode_forward",
    "lode_rightward",
    "lode_backward",
    "lode_leftward",
    "lode_frontback",
    "lode_rightleft",
    "lode_backfront",
    "lode_leftright",
]


def _lode_zz(n: int, i: int, outward: bool) -> np.ndarray:
    """Engine for ``lode_zigzag`` / ``lode_zagzig``.

    Direct port of ``lode_zz`` in ``R/lode-guidance-functions.r:33``.
    """
    r1 = i - 1
    r2 = n - i
    r = min(r1, r2)

    # attempt cohesion in the direction of the closer end
    backward = (i <= n / 2) == outward

    sgn = 0 if r1 == r2 else int((r2 - r1) / abs(r2 - r1))
    if sgn == 0:
        rem: list[int] = []
    else:
        # R: rem <- (i + sgn * (r + 1)) : ((n+1)/2 + sgn * (n-1)/2)
        # `:` always builds a sequence of length |stop - start| + 1,
        # stepping by ±1 toward the stop.
        start = i + sgn * (r + 1)
        stop_num = (n + 1) / 2 + sgn * (n - 1) / 2
        # `(n+1)/2` and `(n-1)/2` use R real division; force to int.
        stop = int(round(stop_num))
        if stop >= start:
            rem = list(range(start, stop + 1))
        else:
            rem = list(range(start, stop - 1, -1))

    zz_step = (1 - 2 * int(backward)) * np.array([1, -1])

    parts: list[int] = [i]
    if r != 0:
        for j in range(1, r + 1):
            parts.extend((i + j * zz_step).tolist())
    if sgn != 0:
        parts.extend(rem)
    return np.asarray(parts, dtype=int)


def lode_zigzag(n: int, i: int) -> np.ndarray:
    """Zigzag outward from ``i`` (R: ``lode_zigzag``).

    Parameters
    ----------
    n : int
        Positive integer length of the permutation.
    i : int
        Starting index, ``1 <= i <= n``.

    Returns
    -------
    numpy.ndarray
        1-based integer permutation of ``range(1, n+1)``.
    """
    return _lode_zz(n, i, outward=True)


def lode_zagzig(n: int, i: int) -> np.ndarray:
    """Zigzag outward from ``i``, starting in the inward direction.

    Parameters
    ----------
    n : int
        Positive integer length of the permutation.
    i : int
        Starting index, ``1 <= i <= n``.

    Returns
    -------
    numpy.ndarray
        1-based integer permutation of ``range(1, n+1)``.
    """
    return _lode_zz(n, i, outward=False)


def lode_forward(n: int, i: int) -> np.ndarray:
    """Forward (increasing) order: ``i, 1..i-1, i+1..n``.

    Parameters
    ----------
    n : int
        Length.
    i : int
        Starting index.

    Returns
    -------
    numpy.ndarray
        1-based integer permutation.
    """
    if i == 1:
        return np.arange(1, n + 1)
    if i == n:
        # R: c(n, 1:(n-1))
        return np.concatenate(([n], np.arange(1, n)))
    return np.concatenate(([i], np.arange(1, i), np.arange(i + 1, n + 1)))


lode_rightward = lode_forward


def lode_backward(n: int, i: int) -> np.ndarray:
    """Backward (decreasing) order: ``i, n..i+1, i-1..1``.

    Parameters
    ----------
    n : int
        Length.
    i : int
        Starting index.

    Returns
    -------
    numpy.ndarray
        1-based integer permutation.
    """
    if i == 1:
        # R: c(i, n:2)
        return np.concatenate(([i], np.arange(n, 1, -1)))
    if i == n:
        # R: n:1
        return np.arange(n, 0, -1)
    return np.concatenate(([i], np.arange(n, i, -1), np.arange(i - 1, 0, -1)))


lode_leftward = lode_backward


def lode_frontback(n: int, i: int) -> np.ndarray:
    """Forward to ``n``, then backward to 1: ``i, i+1..n, i-1..1``.

    Parameters
    ----------
    n : int
        Length.
    i : int
        Starting index.

    Returns
    -------
    numpy.ndarray
        1-based integer permutation.
    """
    if i == 1:
        return np.arange(1, n + 1)
    if i == n:
        return np.arange(n, 0, -1)
    return np.concatenate(
        ([i], np.arange(i + 1, n + 1), np.arange(i - 1, 0, -1))
    )


lode_rightleft = lode_frontback


def lode_backfront(n: int, i: int) -> np.ndarray:
    """Backward to 1, then forward to ``n``: ``i, i-1..1, i+1..n``.

    Parameters
    ----------
    n : int
        Length.
    i : int
        Starting index.

    Returns
    -------
    numpy.ndarray
        1-based integer permutation.
    """
    if i == 1:
        return np.arange(1, n + 1)
    if i == n:
        return np.arange(n, 0, -1)
    return np.concatenate(
        ([i], np.arange(i - 1, 0, -1), np.arange(i + 1, n + 1))
    )


lode_leftright = lode_backfront
