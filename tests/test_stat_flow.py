"""Tests for ``stat_flow`` (R source: tests/testthat/test-stat-flow.r)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from ggalluvial.stat_flow import StatFlow, stat_flow


def _make_letter_data() -> pd.DataFrame:
    """expand.grid(alluvium = letters[1:3], x = 1:2)."""
    return pd.DataFrame(
        {
            "alluvium": list("abc") * 2,
            "x": [1, 1, 1, 2, 2, 2],
        }
    )


# --------------------------------------------------------------------------- #
# Test 1 — weights drive computed columns; weight is dropped
# (port of test-stat-flow.r:3-15)
# --------------------------------------------------------------------------- #


def test_stat_flow_weights_computed_drop_weight() -> None:
    data = _make_letter_data()
    data["stratum"] = ["A", "A", "B", "A", "B", "B"]
    data["y"] = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    data["weight"] = [0.5, 1.0, 1.0, 0.5, 1.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatFlow().compute_panel(data, scales=None)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_allclose(out["n"].to_numpy(), [1.0, 1.0, 0.5, 1.0, 1.0, 0.5])
    np.testing.assert_allclose(
        out["count"].to_numpy(), [1.0, 1.0, 0.5, 2.0, 1.0, 0.5]
    )
    np.testing.assert_allclose(
        out["prop"].to_numpy(),
        [2 / 5, 2 / 5, 1 / 5, 4 / 7, 2 / 7, 1 / 7],
    )
    assert "weight" not in out.columns


def test_stat_flow_lode_factor_order() -> None:
    """R: ``expect_equal(comp$lode, rep(factor(letters[3:1]), times = 2))``."""
    data = _make_letter_data()
    data["stratum"] = ["A", "A", "B", "A", "B", "B"]
    data["y"] = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    data["weight"] = [0.5, 1.0, 1.0, 0.5, 1.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatFlow().compute_panel(data, scales=None)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    # Row order at each x is reversed (c, b, a) due to deposit/interaction logic.
    expected_lode = ["c", "b", "a", "c", "b", "a"]
    assert out["lode"].tolist() == expected_lode


# --------------------------------------------------------------------------- #
# Test 2 — reverse / absolute / negative-y
# (port of test-stat-flow.r:17-41)
# --------------------------------------------------------------------------- #


def _make_neg_data() -> pd.DataFrame:
    df = _make_letter_data()
    df["stratum"] = ["A", "A", "B", "A", "A", "B"]  # LETTERS[c(1,1,2)] recycled
    df["y"] = [1.0, 1.0, 1.0, -1.0, 1.0, -1.0]
    return df


def test_stat_flow_default_orders_with_negatives() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatFlow().compute_panel(_make_neg_data(), scales=None)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(), [1.5, 0.5, 2.5, -1.5, -0.5, 0.5]
    )


def test_stat_flow_reverse_false_with_negatives() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatFlow().compute_panel(_make_neg_data(), scales=None, reverse=False)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(), [2.5, 0.5, 1.5, -1.5, -0.5, 0.5]
    )


def test_stat_flow_reverse_and_absolute_false() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatFlow().compute_panel(
            _make_neg_data(), scales=None, reverse=False, absolute=False
        )
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(), [0.5, 2.5, 1.5, -1.5, -0.5, 0.5]
    )


# --------------------------------------------------------------------------- #
# Test 3 — aes_bind ordering
# (port of test-stat-flow.r:43-65)
# --------------------------------------------------------------------------- #


def _make_aes_bind_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "alluvium": list("abcd") * 2,
            "x": [1, 1, 1, 1, 2, 2, 2, 2],
            "stratum": ["A", "A", "A", "B", "B", "A", "C", "A"],
            "y": [1.0] * 8,
            "fill": ["red", "blue", "blue", "blue", "red", "blue", "blue", "blue"],
        }
    )


def test_stat_flow_default_aes_bind() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatFlow().compute_panel(_make_aes_bind_data(), scales=None)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(),
        [2.5, 1.5, 0.5, 3.5, 1.5, 0.5, 2.5, 3.5],
    )


def test_stat_flow_aes_bind_flows() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatFlow().compute_panel(
            _make_aes_bind_data(), scales=None, aes_bind="flows"
        )
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(),
        [1.5, 2.5, 0.5, 3.5, 1.5, 0.5, 2.5, 3.5],
    )


def test_stat_flow_aes_bind_alluvia_warns() -> None:
    """`aes.bind = 'alluvia'` only works for stat_alluvium; stat_flow downgrades to 'flows'."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatFlow().compute_panel(
            _make_aes_bind_data(), scales=None, aes_bind="alluvia"
        )
    assert any("flows" in str(rec.message) for rec in w)


# --------------------------------------------------------------------------- #
# Test 4 — missingness preservation
# (port of test-stat-flow.r:67-78)
# --------------------------------------------------------------------------- #


def test_stat_flow_preserves_missingness() -> None:
    data = pd.DataFrame(
        {
            "x": [1, 2, 2, 3],
            "stratum": pd.Categorical(["A", "B", "A", "B"]),
            "alluvium": [1, 2, 1, 2],
            "PANEL": pd.Categorical([1, 1, 1, 1]),
            "group": [1, 2, 3, 4],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        comp = StatFlow().compute_panel(data, scales=None)
    # R: complete.cases -> 4 TRUE, 2 FALSE; sorted: c(F, F, T, T, T, T)
    complete = comp.notna().all(axis=1).tolist()
    assert sorted(complete) == [False, False, True, True, True, True]


# --------------------------------------------------------------------------- #
# Layer constructor + class registration
# --------------------------------------------------------------------------- #


def test_stat_flow_constructor_returns_layer() -> None:
    layer = stat_flow()
    assert hasattr(layer, "stat")


def test_stat_flow_registered_in_registry() -> None:
    from ggplot2_py.stat import Stat

    assert Stat._registry["Flow"] is StatFlow
    assert Stat._registry["flow"] is StatFlow
