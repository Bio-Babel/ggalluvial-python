"""Tests for ``lode_guidance`` (R source: tests/testthat — implicit; R reference values).

Reference values harvested from the R package via:

    /home/groups/xiaojie/nianping/Conda_Files/envs/ggrepel-dev/bin/R \
        -e 'library(ggalluvial); ...'
"""

from __future__ import annotations

import numpy as np
import pytest

from ggalluvial.lode_guidance import (
    lode_backfront,
    lode_backward,
    lode_forward,
    lode_frontback,
    lode_leftright,
    lode_leftward,
    lode_rightleft,
    lode_rightward,
    lode_zagzig,
    lode_zigzag,
)


# Reference table: (function_name, n, i, expected_perm). Harvested from R.
_REF: list[tuple[str, int, int, list[int]]] = [
    # zigzag
    ("zigzag", 1, 1, [1]),
    ("zigzag", 2, 1, [1, 2]),
    ("zigzag", 2, 2, [2, 1]),
    ("zigzag", 3, 1, [1, 2, 3]),
    ("zigzag", 3, 2, [2, 3, 1]),
    ("zigzag", 3, 3, [3, 2, 1]),
    ("zigzag", 4, 1, [1, 2, 3, 4]),
    ("zigzag", 4, 2, [2, 1, 3, 4]),
    ("zigzag", 4, 3, [3, 4, 2, 1]),
    ("zigzag", 4, 4, [4, 3, 2, 1]),
    ("zigzag", 5, 1, [1, 2, 3, 4, 5]),
    ("zigzag", 5, 2, [2, 1, 3, 4, 5]),
    ("zigzag", 5, 3, [3, 4, 2, 5, 1]),
    ("zigzag", 5, 4, [4, 5, 3, 2, 1]),
    ("zigzag", 5, 5, [5, 4, 3, 2, 1]),
    # zagzig
    ("zagzig", 3, 2, [2, 1, 3]),
    ("zagzig", 4, 2, [2, 3, 1, 4]),
    ("zagzig", 4, 3, [3, 2, 4, 1]),
    ("zagzig", 5, 1, [1, 2, 3, 4, 5]),
    # forward / rightward
    ("forward", 1, 1, [1]),
    ("forward", 5, 3, [3, 1, 2, 4, 5]),
    ("forward", 5, 5, [5, 1, 2, 3, 4]),
    ("forward", 8, 1, [1, 2, 3, 4, 5, 6, 7, 8]),
    ("forward", 8, 8, [8, 1, 2, 3, 4, 5, 6, 7]),
    # backward / leftward
    ("backward", 1, 1, [1]),
    ("backward", 5, 3, [3, 5, 4, 2, 1]),
    ("backward", 5, 5, [5, 4, 3, 2, 1]),
    ("backward", 8, 1, [1, 8, 7, 6, 5, 4, 3, 2]),
    ("backward", 8, 8, [8, 7, 6, 5, 4, 3, 2, 1]),
    # frontback / rightleft
    ("frontback", 5, 3, [3, 4, 5, 2, 1]),
    ("frontback", 8, 4, [4, 5, 6, 7, 8, 3, 2, 1]),
    ("frontback", 8, 8, [8, 7, 6, 5, 4, 3, 2, 1]),
    # backfront / leftright
    ("backfront", 5, 3, [3, 2, 1, 4, 5]),
    ("backfront", 8, 5, [5, 4, 3, 2, 1, 6, 7, 8]),
    ("backfront", 8, 1, [1, 2, 3, 4, 5, 6, 7, 8]),
]

_DISPATCH = {
    "zigzag": lode_zigzag,
    "zagzig": lode_zagzig,
    "forward": lode_forward,
    "backward": lode_backward,
    "frontback": lode_frontback,
    "backfront": lode_backfront,
}


@pytest.mark.parametrize(("name", "n", "i", "expected"), _REF)
def test_against_r_reference(name: str, n: int, i: int, expected: list[int]) -> None:
    fn = _DISPATCH[name]
    result = fn(n, i)
    assert isinstance(result, np.ndarray)
    assert result.tolist() == expected


def test_aliases_are_identical() -> None:
    """R aliases: ``rightward = forward``, ``leftward = backward``,
    ``rightleft = frontback``, ``leftright = backfront``.
    """
    assert lode_rightward is lode_forward
    assert lode_leftward is lode_backward
    assert lode_rightleft is lode_frontback
    assert lode_leftright is lode_backfront


@pytest.mark.parametrize("fn", list(_DISPATCH.values()))
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
def test_returns_permutation_of_1_to_n(fn, n) -> None:
    for i in range(1, n + 1):
        out = fn(n, i)
        assert sorted(out.tolist()) == list(range(1, n + 1))


@pytest.mark.parametrize("fn", list(_DISPATCH.values()))
@pytest.mark.parametrize("n", [1, 3, 5, 8])
def test_starts_at_i(fn, n) -> None:
    for i in range(1, n + 1):
        assert int(fn(n, i)[0]) == i
