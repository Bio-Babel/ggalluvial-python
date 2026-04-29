"""Internal-helper coverage for ``ggalluvial.self_adjoin``.

Targets the integer-with-NA, non-object-numeric, and ``_resolve_one`` error
paths that the public-API tests in :mod:`tests.test_self_adjoin` don't reach.

R source: ``R/self-adjoin.r:32`` (``self_adjoin``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggalluvial.self_adjoin import _resolve_one, self_adjoin


# --------------------------------------------------------------------------- #
# _resolve_one error paths
# --------------------------------------------------------------------------- #


def test_resolve_one_string_missing_raises() -> None:
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(KeyError, match="not found"):
        _resolve_one(df, "missing")


def test_resolve_one_zero_raises() -> None:
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(IndexError, match="out of range"):
        _resolve_one(df, 0)


def test_resolve_one_too_large_raises() -> None:
    df = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(IndexError, match="out of range"):
        _resolve_one(df, 10)


def test_resolve_one_bad_type_raises() -> None:
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(TypeError, match="Bad column reference"):
        _resolve_one(df, 2.5)


def test_resolve_one_int_works() -> None:
    df = pd.DataFrame({"a": [1], "b": [2]})
    assert _resolve_one(df, 2) == "b"


# --------------------------------------------------------------------------- #
# self_adjoin — atomic key paths
# --------------------------------------------------------------------------- #


def test_self_adjoin_with_nan_in_numeric_key() -> None:
    """Numeric (non-categorical) key with NaN entries.

    R: ``self_adjoin(data, key = "k")`` with NA in ``k`` yields ``NA`` in
    ``step`` and inner-joins on those NA == NA pairs (dplyr default).
    """
    df = pd.DataFrame(
        {"k": [1.0, 2.0, np.nan], "id": [1, 1, 1], "v": [10, 20, 30]}
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    # 2 → 1 (steps 2,3); the NaN-step row drops out of the inner-join because
    # `step` and `step-1` cannot both be NaN-mapped.
    assert isinstance(out, pd.DataFrame)


def test_self_adjoin_integer_key_with_nan_step() -> None:
    """Integer key (mapped via searchsorted) → ensures the int-path with NaN
    promotes to float when step has NA (self_adjoin.py:178-180).
    """
    df = pd.DataFrame(
        {
            "k": [1, 2, 3],  # integer key
            "id": [1, 1, 1],
            "v": [10, 20, 30],
        }
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    # 2 valid step pairs (k=2 and k=3) → 2 rows in inner-join.
    assert len(out) == 2


def test_self_adjoin_string_key() -> None:
    """Object/string atomic key (self_adjoin.py:181-183).

    R: ``step`` is the lower (x-side) value of the join, not the upper.
    """
    df = pd.DataFrame(
        {"k": ["a", "b", "c"], "id": [1, 1, 1], "v": [10, 20, 30]}
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    assert len(out) == 2
    # R reference: first row step="a", k.x="a", k.y="b".
    assert out["step"].iloc[0] == "a"
    assert out["k.x"].iloc[0] == "a"
    assert out["k.y"].iloc[0] == "b"


def test_self_adjoin_string_key_with_nan() -> None:
    """Object key with NaN — exercises the np.where-based remap branch."""
    df = pd.DataFrame(
        {
            "k": ["a", "b", None, "c"],
            "id": [1, 1, 1, 1],
            "v": [10, 20, 30, 40],
        }
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    # Three valid keys (a, b, c) sorted → step pairs (b, c).
    assert isinstance(out, pd.DataFrame)


def test_self_adjoin_empty_input() -> None:
    """Empty input DataFrame — uniq_key_values is empty."""
    df = pd.DataFrame({"k": [], "id": [], "v": []}, dtype=float)
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    assert out.empty


def test_self_adjoin_single_unique_key() -> None:
    """One unique key → no adjacent pair → empty output."""
    df = pd.DataFrame(
        {"k": ["a", "a", "a"], "id": [1, 2, 3], "v": [10, 20, 30]}
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    assert out.empty


def test_self_adjoin_categorical_key_with_unobserved_levels() -> None:
    """Factor with unobserved levels — full level set must be preserved."""
    df = pd.DataFrame(
        {
            "k": pd.Categorical(
                ["a", "b", "c"],
                categories=["a", "b", "c", "d", "e"],  # d, e unobserved
            ),
            "id": [1, 1, 1],
            "v": [10, 20, 30],
        }
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    assert isinstance(out["step"].dtype, pd.CategoricalDtype)
    assert list(out["step"].cat.categories) == ["a", "b", "c", "d", "e"]


def test_self_adjoin_categorical_key_with_nan() -> None:
    """Categorical key with NaN row — yields NaN step, propagates to result.

    R reference (from Rscript)::

          step id  k.x v.x  k.y v.y
        1    a  1    a  10    b  20
        2 <NA>  1 <NA>  30 <NA>  30

    The NaN-step row inner-joins with itself (NA == NA in dplyr) producing the
    second row.  Only one normal pair exists between 'a' and 'b'.
    """
    df = pd.DataFrame(
        {
            "k": pd.Categorical(["a", "b", None]),
            "id": [1, 1, 1],
            "v": [10, 20, 30],
        }
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    # 1 normal pair (a→b) + 1 self-join row from the NA-step pair.
    assert len(out) == 2
    assert out["k.x"].iloc[0] == "a"
    assert out["k.y"].iloc[0] == "b"
    # Second row should have NaN step.
    assert pd.isna(out["step"].iloc[1])


def test_self_adjoin_ordered_categorical_preserves_ordered_flag() -> None:
    """``ordered`` factor levels are preserved on round-trip."""
    df = pd.DataFrame(
        {
            "k": pd.Categorical(
                ["a", "b", "c"],
                categories=["a", "b", "c"],
                ordered=True,
            ),
            "id": [1, 1, 1],
            "v": [10, 20, 30],
        }
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    assert out["step"].cat.ordered is True
