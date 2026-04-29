"""Tests for ``stat_stratum`` (R source: tests/testthat/test-stat-stratum.r)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggalluvial.stat_stratum import StatStratum, stat_stratum


# --------------------------------------------------------------------------- #
# weights drive computed columns but `weight` is dropped
# (port of test-stat-stratum.r:3-14)
# --------------------------------------------------------------------------- #


def test_stat_stratum_weights_computed_drop_weight() -> None:
    data = pd.DataFrame(
        {
            "x": [1, 1, 2, 2, 2],
            "stratum": ["A", "B", "A", "B", "B"],
            "y": [1.0, 1.0, 1.0, 1.0, 2.0],
            "weight": [0.5, 1.0, 0.5, 1.0, 1.5],
        }
    )
    out = StatStratum().compute_panel(data, scales=None)
    out = out.sort_values(["x", "stratum"]).reset_index(drop=True)
    np.testing.assert_allclose(out["n"].to_numpy(), [0.5, 1.0, 0.5, 2.5])
    np.testing.assert_allclose(out["count"].to_numpy(), [0.5, 1.0, 0.5, 4.0])
    np.testing.assert_allclose(
        out["prop"].to_numpy(), [1 / 3, 2 / 3, 1 / 9, 8 / 9]
    )
    assert "lode" not in out.columns
    assert "weight" not in out.columns


# --------------------------------------------------------------------------- #
# reverse / absolute / negative-y interactions
# (port of test-stat-stratum.r:16-50)
# --------------------------------------------------------------------------- #


def _make_neg_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stratum": ["A", "B", "A", "B"],
            "x": [1, 1, 2, 2],
            "y": [1.0, 1.0, -1.0, -1.0],
        }
    )


def test_stat_stratum_default_orders_strata() -> None:
    """Default: reverse=True, absolute=True."""
    out = StatStratum().compute_panel(_make_neg_data(), scales=None)
    out = out.sort_values(["x", "stratum"]).reset_index(drop=True)
    np.testing.assert_array_equal(out["y"].to_numpy(), [1.5, 0.5, -1.5, -0.5])


def test_stat_stratum_reverse_false() -> None:
    out = StatStratum().compute_panel(_make_neg_data(), scales=None, reverse=False)
    out = out.sort_values(["x", "stratum"]).reset_index(drop=True)
    np.testing.assert_array_equal(out["y"].to_numpy(), [0.5, 1.5, -0.5, -1.5])


def test_stat_stratum_absolute_false() -> None:
    out = StatStratum().compute_panel(_make_neg_data(), scales=None, absolute=False)
    out = out.sort_values(["x", "stratum"]).reset_index(drop=True)
    np.testing.assert_array_equal(out["y"].to_numpy(), [1.5, 0.5, -0.5, -1.5])


def test_stat_stratum_reverse_and_absolute_false() -> None:
    out = StatStratum().compute_panel(
        _make_neg_data(), scales=None, reverse=False, absolute=False
    )
    out = out.sort_values(["x", "stratum"]).reset_index(drop=True)
    np.testing.assert_array_equal(out["y"].to_numpy(), [0.5, 1.5, -1.5, -0.5])


# --------------------------------------------------------------------------- #
# layer constructor returns a Layer
# --------------------------------------------------------------------------- #


def test_stat_stratum_constructor_returns_layer() -> None:
    layer = stat_stratum()
    # ggplot2_py.Layer is a ggproto class; instances expose `geom`, `stat`, `position`.
    assert hasattr(layer, "stat")
    assert hasattr(layer, "geom")
    assert hasattr(layer, "position")


# --------------------------------------------------------------------------- #
# StatStratum classes contracted attributes
# --------------------------------------------------------------------------- #


def test_stat_stratum_class_attributes() -> None:
    assert StatStratum.required_aes == ("x",)
    # Registered in the Stat class registry under "Stratum" / "stratum".
    from ggplot2_py.stat import Stat

    assert "Stratum" in Stat._registry
    assert Stat._registry["Stratum"] is StatStratum
    assert Stat._registry["stratum"] is StatStratum


# --------------------------------------------------------------------------- #
# alluvia → lodes pathway via setup_data
# --------------------------------------------------------------------------- #


def test_stat_stratum_setup_data_alluvia_to_lodes(
    titanic_alluvia: pd.DataFrame,
) -> None:
    # Rename Titanic columns to alluvia "axisN" form, omit non-axis cols.
    df = titanic_alluvia.rename(
        columns={
            "Class": "axis1",
            "Sex": "axis2",
            "Age": "axis3",
            "Survived": "axis4",
            "Freq": "y",
        }
    )
    out = StatStratum.setup_data(df, params={"na_rm": False, "discern": False})
    # After to_lodes_form, columns include alluvium, x, stratum.
    assert {"alluvium", "x", "stratum"}.issubset(out.columns)
    # `x` should be contiguous integers 1..4.
    assert sorted(out["x"].unique().tolist()) == [1, 2, 3, 4]


def test_stat_stratum_setup_data_lodes_passthrough() -> None:
    """If data is already in lodes form, setup_data should preserve it."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = StatStratum.setup_data(df, params={"na_rm": False})
    assert {"x", "stratum", "alluvium", "y"}.issubset(out.columns)
    assert len(out) == 4
