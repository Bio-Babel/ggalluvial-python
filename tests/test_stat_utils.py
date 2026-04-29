"""Tests for ``stat_utils`` (R source: R/stat-utils.r).

R reference values harvested via:
    Rscript -e 'ns <- asNamespace("ggalluvial"); ...'
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggalluvial.stat_utils import (
    DISTILL_VALS,
    contiguate,
    cumulate,
    deposit_data,
    distill_fun,
    get_alluvial_type,
    get_axes,
    na_keep,
)


# --------------------------------------------------------------------------- #
# get_axes
# --------------------------------------------------------------------------- #


def test_get_axes_orders_by_number() -> None:
    # R: get_axes(c("axis1","axis3","axis")) → c(3, 1, 2)
    # Python returns names; verify the names in the same order.
    assert get_axes(["axis1", "axis3", "axis"]) == ["axis", "axis1", "axis3"]


def test_get_axes_skips_non_axis_names() -> None:
    assert get_axes(["x", "axis2", "y", "axis1"]) == ["axis1", "axis2"]


def test_get_axes_duplicates_raises() -> None:
    with pytest.raises(ValueError, match="Duplicated"):
        get_axes(["axis1", "axis1"])


# --------------------------------------------------------------------------- #
# contiguate
# --------------------------------------------------------------------------- #


def test_contiguate_strings() -> None:
    np.testing.assert_array_equal(
        contiguate(np.array(["b", "a", "c", "a"])), [2, 1, 3, 1]
    )


def test_contiguate_numeric() -> None:
    np.testing.assert_array_equal(contiguate(np.array([10, 20, 5])), [2, 3, 1])


def test_contiguate_factor() -> None:
    cat = pd.Categorical(["b", "a", "c"], categories=["a", "b", "c"])
    np.testing.assert_array_equal(contiguate(cat), [2, 1, 3])


# --------------------------------------------------------------------------- #
# cumulate
# --------------------------------------------------------------------------- #


def test_cumulate_positive() -> None:
    np.testing.assert_allclose(cumulate([1, 2, 3]), [0.5, 2.0, 4.5])


def test_cumulate_negative() -> None:
    np.testing.assert_allclose(cumulate([-1, -2, -3]), [-5.5, -4.0, -1.5])


def test_cumulate_unordered_positive() -> None:
    np.testing.assert_allclose(cumulate([2, 3, 1]), [1.0, 3.5, 5.5])


def test_cumulate_zeros() -> None:
    np.testing.assert_array_equal(cumulate([0, 0, 0]), [0, 0, 0])


def test_cumulate_empty() -> None:
    assert cumulate([]).size == 0


def test_cumulate_mixed_signs_raises() -> None:
    with pytest.raises(ValueError):
        cumulate([1, -2, 3])


# --------------------------------------------------------------------------- #
# distill_fun
# --------------------------------------------------------------------------- #


def test_distill_first_last_most() -> None:
    s = ["a", "b", "a"]
    assert distill_fun("first")(s) == "a"
    assert distill_fun("last")(s) == "a"
    assert distill_fun("most")(s) == "a"


def test_distill_callable_passthrough() -> None:
    fn = lambda x: sum(x)
    assert distill_fun(fn)([1, 2, 3]) == 6


def test_distill_unknown_raises() -> None:
    with pytest.raises(ValueError):
        distill_fun("nope")


def test_distill_vals_constant() -> None:
    assert DISTILL_VALS == ("first", "last", "most")


# --------------------------------------------------------------------------- #
# na_keep
# --------------------------------------------------------------------------- #


def test_na_keep_lodes_factor() -> None:
    df = pd.DataFrame({"stratum": pd.Categorical(["a", None], categories=["a", "b"])})
    out = na_keep(df, "lodes")
    # pandas Categorical can't hold NaN as a category, so the port uses a
    # sentinel string label "<NA>" (or a uniquified variant) instead.
    cats = list(out["stratum"].cat.categories)
    assert "<NA>" in cats
    assert out["stratum"].iloc[1] == "<NA>"


def test_na_keep_lodes_string() -> None:
    df = pd.DataFrame({"stratum": ["a", None]})
    out = na_keep(df, "lodes")
    assert out["stratum"].iloc[1] == ""


def test_na_keep_alluvia_string() -> None:
    df = pd.DataFrame({"axis1": ["a", None], "axis2": ["c", "d"]})
    out = na_keep(df, "alluvia")
    assert out["axis1"].iloc[1] == ""


# --------------------------------------------------------------------------- #
# deposit_data — sanity check that 'deposit' is a permutation of 1..n_strata
# --------------------------------------------------------------------------- #


def test_deposit_data_decreasing_na() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "yneg": [False, False, False, False],
            "stratum": ["a", "b", "a", "b"],
            "y": [3.0, 1.0, 2.0, 4.0],
        }
    )
    out = deposit_data(df, decreasing=None, reverse=True, absolute=True)
    # 4 unique (x, yneg, stratum) combos; deposit ranks should be 1..4.
    deps = (
        out[["x", "yneg", "stratum", "deposit"]]
        .drop_duplicates()
        .sort_values("deposit")["deposit"]
        .tolist()
    )
    assert deps == [1, 2, 3, 4]


def test_deposit_data_decreasing_true_orders_by_y() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "yneg": [False, False, False, False],
            "stratum": ["a", "b", "a", "b"],
            "y": [3.0, 1.0, 2.0, 4.0],
        }
    )
    out = deposit_data(df, decreasing=True, reverse=False, absolute=False)
    # Within x=1: 'a' has y=3, 'b' has y=1 → 'a' should rank higher (lower deposit).
    rank_x1 = out[out["x"] == 1].drop_duplicates("stratum").set_index("stratum")["deposit"]
    assert rank_x1["a"] < rank_x1["b"]


# --------------------------------------------------------------------------- #
# get_alluvial_type
# --------------------------------------------------------------------------- #


def test_get_alluvial_type_alluvia() -> None:
    df = pd.DataFrame(
        {"axis1": ["a", "a", "b"], "axis2": ["c", "d", "c"]}
    )
    assert get_alluvial_type(df) == "alluvia"


def test_get_alluvial_type_lodes() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "b", "c", "d"],
            "alluvium": [1, 1, 2, 2],
        }
    )
    assert get_alluvial_type(df) == "lodes"


def test_get_alluvial_type_none() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert get_alluvial_type(df) == "none"
