"""Tests for ``geom_flow`` + ``positions_to_flow`` (R source: tests/testthat/test-geom-flow.r)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggalluvial.geom_flow import GeomFlow, geom_flow, positions_to_flow


# --------------------------------------------------------------------------- #
# positions_to_flow — port of test-geom-flow.r:3-17
# --------------------------------------------------------------------------- #


def test_positions_to_flow_spline() -> None:
    out = positions_to_flow(
        1.0, 2.0, 0.0, 1.0, 1.0, 2.0, 1.3, 1.7,
        knot_prop=False, curve_type="spline",
        curve_range=None, segments=None,
    )
    assert len(out) == 8
    np.testing.assert_allclose(
        out["x"].to_numpy(),
        np.array([1.0, 2.3, 0.3, 2.0, 2.0, 0.3, 2.3, 1.0]),
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        sorted(out["y"].unique().tolist()), [0.0, 1.0, 2.0]
    )
    np.testing.assert_array_equal(
        sorted(out["shape"].unique().tolist()), [0, 1]
    )


def test_positions_to_flow_cubic() -> None:
    out = positions_to_flow(
        1.0, 2.0, 0.0, 1.0, 1.0, 2.0, 1.3, 1.7,
        knot_prop=False, curve_type="cubic",
        curve_range=None, segments=8,
    )
    # R: nrow == 2 * 8 + 2 == 18
    assert len(out) == 2 * 8 + 2
    expected_xs = np.arange(1.0, 2.0 + 0.125 / 2, 0.125)
    np.testing.assert_allclose(np.sort(out["x"].unique()), expected_xs)
    np.testing.assert_array_equal(out["shape"].unique().tolist(), [0])


def test_positions_to_flow_segments_clamped() -> None:
    """Segments < 3 are silently clamped to 3."""
    out = positions_to_flow(
        0.0, 1.0, 0.0, 1.0, 0.5, 1.5, 0.2, 0.2,
        knot_prop=True, curve_type="linear",
        curve_range=None, segments=1,
    )
    assert len(out) == 2 * (3 + 1)


# --------------------------------------------------------------------------- #
# GeomFlow class contract
# --------------------------------------------------------------------------- #


def test_geom_flow_class_attributes() -> None:
    assert GeomFlow.required_aes == ("x", "y", "ymin", "ymax")
    da = dict(GeomFlow.default_aes)
    assert da["fill"] == "gray"
    assert da["alpha"] == 0.5


def test_geom_flow_setup_data_adds_columns() -> None:
    data = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "y": [0.5, 0.5],
            "ymin": [0.0, 0.0],
            "ymax": [1.0, 1.0],
        }
    )
    out = GeomFlow.setup_data(
        data, params={"width": 1.0 / 3.0, "knot_pos": 1.0 / 4.0}
    )
    assert "xmin" in out.columns
    assert "xmax" in out.columns
    assert "knot_pos" in out.columns
    assert pytest.approx(out["knot_pos"].iloc[0]) == 1.0 / 4.0


# --------------------------------------------------------------------------- #
# Layer constructor + registration + arg validation
# --------------------------------------------------------------------------- #


def test_geom_flow_constructor_returns_layer() -> None:
    layer = geom_flow()
    assert hasattr(layer, "geom")


def test_geom_flow_invalid_outline_type() -> None:
    with pytest.raises(ValueError, match="should be one of"):
        geom_flow(outline_type="weird")


def test_geom_flow_invalid_aes_flow() -> None:
    with pytest.raises(ValueError, match="should be one of"):
        geom_flow(aes_flow="sideways")


def test_geom_flow_registered() -> None:
    from ggplot2_py.geom import Geom

    assert Geom._registry["Flow"] is GeomFlow
    assert Geom._registry["flow"] is GeomFlow
