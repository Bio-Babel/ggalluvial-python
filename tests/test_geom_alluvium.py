"""Tests for ``geom_alluvium`` + ``data_to_alluvium`` (R: tests/testthat/test-geom-alluvium.r — vdiffr only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggalluvial.geom_alluvium import GeomAlluvium, data_to_alluvium, geom_alluvium


def test_data_to_alluvium_one_axis() -> None:
    """Single-axis path emits a 4-vertex closed rectangle."""
    df = pd.DataFrame(
        {
            "x": [1.0],
            "ymin": [0.0],
            "ymax": [1.0],
            "width": [1.0 / 3.0],
            "knot_pos": [0.25],
        }
    )
    out = data_to_alluvium(df, knot_prop=True, curve_type="spline")
    assert len(out) == 4
    np.testing.assert_array_equal(
        out["bound"].to_numpy(), [0, 0, 1, 1]
    )


def test_data_to_alluvium_xspline_two_axes() -> None:
    """Two-axis xspline path: shape vertices form correct count."""
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "ymin": [0.0, 0.5],
            "ymax": [1.0, 1.5],
            "width": [1.0 / 3.0, 1.0 / 3.0],
            "knot_pos": [0.25, 0.25],
        }
    )
    out = data_to_alluvium(df, knot_prop=True, curve_type="xspline")
    # R: rep_pattern = c(3, 3) for n=2 → 6 + 6 = 12 rows total
    assert len(out) == 12


def test_data_to_alluvium_linear_curve() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "ymin": [0.0, 0.5],
            "ymax": [1.0, 1.5],
            "width": [1.0 / 3.0, 1.0 / 3.0],
            "knot_pos": [0.25, 0.25],
        }
    )
    out = data_to_alluvium(
        df, knot_prop=False, curve_type="linear", curve_range=None, segments=8
    )
    # 1 + (8+1) + 1 = 11 per side; bound has 22 entries, half each.
    assert len(out) == 22
    np.testing.assert_array_equal(out["shape"].unique(), [0])


def test_geom_alluvium_class_attributes() -> None:
    assert GeomAlluvium.required_aes == ("x", "y", "ymin", "ymax")
    da = dict(GeomAlluvium.default_aes)
    assert da["fill"] == "gray"
    assert da["alpha"] == 0.5


def test_geom_alluvium_setup_data_adds_knot_pos() -> None:
    data = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "y": [0.5, 0.5],
            "ymin": [0.0, 0.0],
            "ymax": [1.0, 1.0],
            "alluvium": [1, 1],
        }
    )
    out = GeomAlluvium.setup_data(data, params={"knot_pos": 1.0 / 4.0})
    assert "knot_pos" in out.columns
    assert pytest.approx(out["knot_pos"].iloc[0]) == 1.0 / 4.0


def test_geom_alluvium_constructor_returns_layer() -> None:
    layer = geom_alluvium()
    assert hasattr(layer, "geom")


def test_geom_alluvium_invalid_outline_type() -> None:
    with pytest.raises(ValueError, match="should be one of"):
        geom_alluvium(outline_type="weird")


def test_geom_alluvium_registered() -> None:
    from ggplot2_py.geom import Geom

    assert Geom._registry["Alluvium"] is GeomAlluvium
    assert Geom._registry["alluvium"] is GeomAlluvium
