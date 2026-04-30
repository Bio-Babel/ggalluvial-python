"""End-to-end ``draw_panel``/``draw_group`` tests for the four ggalluvial geoms.

Exercises the rendering pipelines that R's testthat suite covers via vdiffr
visual snapshots (which Python cannot replay).  Instead of comparing pixels we
verify structural invariants of the ``grob_tree`` outputs: number of children,
names following R's ``grobName(grob, "geom_*")`` convention, polygon-vs-line
counts per ``outline_type``, etc.

R sources:

* ``R/geom-alluvium.r:`` ``GeomAlluvium$draw_group``
* ``R/geom-flow.r:`` ``GeomFlow$draw_panel``
* ``R/geom-lode.r:`` ``GeomLode$draw_panel`` (lifted from ``GeomRect``)
* ``R/geom-stratum.r:`` ``GeomStratum$draw_panel`` (lifted from ``GeomRect``)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import grid_py as grid
from ggplot2_py.coord import CoordCartesian

from ggalluvial.geom_alluvium import GeomAlluvium, data_to_alluvium
from ggalluvial.geom_flow import GeomFlow, positions_to_flow
from ggalluvial.geom_lode import GeomLode
from ggalluvial.geom_stratum import GeomStratum


# --------------------------------------------------------------------------- #
# Shared fixtures
# --------------------------------------------------------------------------- #


def _coord_panel():
    """Identity-like ``CoordCartesian`` and a permissive panel-params dict.

    A range of ``[-10, 10]`` is comfortably wider than the test fixtures so
    rescaling doesn't squash any geometry to the unit interval boundaries.
    """
    coord = CoordCartesian()
    panel_params = {"x_range": [-10.0, 10.0], "y_range": [-10.0, 10.0]}
    return coord, panel_params


def _flow_panel_data() -> pd.DataFrame:
    """Two-axis flow input with one ``alluvium`` per row.

    Matches the shape produced by ``StatFlow$compute_panel`` for a tiny
    two-axis input (one ``alluvium`` per axis, one row per alluvium*axis).
    """
    return pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "alluvium": [1, 1, 2, 2],
            "xmin": [1 - 1 / 6, 2 - 1 / 6, 1 - 1 / 6, 2 - 1 / 6],
            "xmax": [1 + 1 / 6, 2 + 1 / 6, 1 + 1 / 6, 2 + 1 / 6],
            "knot_pos": [0.25, 0.25, 0.25, 0.25],
            "y": [0.5, 1.0, 1.5, 1.5],
            "ymin": [0.0, 0.5, 1.0, 1.0],
            "ymax": [1.0, 1.5, 2.0, 2.0],
            "fill": ["red", "red", "blue", "blue"],
            "alpha": [0.5, 0.5, 0.5, 0.5],
            "colour": ["black", "black", "black", "black"],
            "linewidth": [0.5, 0.5, 0.5, 0.5],
            "linetype": [1, 1, 1, 1],
            "size": [0.5, 0.5, 0.5, 0.5],
        }
    )


# --------------------------------------------------------------------------- #
# GeomFlow.draw_panel
# --------------------------------------------------------------------------- #


def test_geom_flow_draw_panel_default_outline_both() -> None:
    """``outline_type='both'`` returns one polygon + one line tree per flow."""
    data = _flow_panel_data()
    coord, panel_params = _coord_panel()
    grob = GeomFlow.draw_panel(data, panel_params, coord)
    # One alluvium → one self-adjoined flow → one (polygon, line) pair.
    assert isinstance(grob, grid.GTree)
    assert grob.name.startswith("geom_flow")
    assert grob.n_children() == 2  # 2 flows × 1 grob_tree each


def test_geom_flow_draw_panel_outline_full() -> None:
    """``outline_type='full'`` emits a single x-spline polygon per flow."""
    data = _flow_panel_data()
    coord, panel_params = _coord_panel()
    grob = GeomFlow.draw_panel(data, panel_params, coord, outline_type="full")
    # In "full" mode each flow contributes one xspline_grob (no line tree).
    assert isinstance(grob, grid.GTree)
    assert grob.n_children() == 2


def test_geom_flow_draw_panel_outline_lower_upper() -> None:
    for outline_type in ("lower", "upper"):
        data = _flow_panel_data()
        coord, panel_params = _coord_panel()
        grob = GeomFlow.draw_panel(
            data, panel_params, coord, outline_type=outline_type
        )
        assert isinstance(grob, grid.GTree)
        assert grob.n_children() == 2  # same structure as ``both`` per row


def test_geom_flow_draw_panel_aes_flow_backward() -> None:
    data = _flow_panel_data()
    coord, panel_params = _coord_panel()
    grob = GeomFlow.draw_panel(
        data, panel_params, coord, aes_flow="backward"
    )
    assert isinstance(grob, grid.GTree)
    assert grob.n_children() == 2


def test_geom_flow_draw_panel_parametric_curves() -> None:
    """All non-spline curves must build without error and yield grobs."""
    coord, panel_params = _coord_panel()
    for curve_type in ("linear", "cubic", "quintic", "sine",
                       "arctangent", "sigmoid"):
        data = _flow_panel_data()
        grob = GeomFlow.draw_panel(
            data, panel_params, coord,
            curve_type=curve_type, segments=8,
        )
        assert isinstance(grob, grid.GTree), curve_type
        assert grob.n_children() == 2


def test_geom_flow_draw_panel_drops_one_sided() -> None:
    """One-sided rows (NA in either bound) are dropped before self-join.

    R/geom-flow.r:117 calls ``data <- data[complete.cases(data), ]`` before
    ``self_adjoin``.  Dropping row 2 (alluvium 2, axis 1) leaves alluvium 1
    with both axes (1 join pair) and alluvium 2 with only axis 2 (no pair).
    """
    df = _flow_panel_data()
    df.loc[2, "ymin"] = np.nan  # alluvium 2's first axis becomes one-sided
    coord, panel_params = _coord_panel()
    grob = GeomFlow.draw_panel(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)
    # Only alluvium 1 produces a flow; alluvium 2 lost a row.
    assert grob.n_children() == 1


def test_geom_flow_draw_panel_empty_input() -> None:
    """Empty input yields an empty (0-child) ``gTree`` (R: ``grobTree()``)."""
    df = _flow_panel_data().iloc[0:0].copy()
    coord, panel_params = _coord_panel()
    grob = GeomFlow.draw_panel(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)
    assert grob.n_children() == 0
    assert grob.name.startswith("geom_flow")


def test_geom_flow_draw_panel_invalid_outline_type() -> None:
    df = _flow_panel_data()
    coord, panel_params = _coord_panel()
    with pytest.raises(ValueError, match="should be one of"):
        GeomFlow.draw_panel(df, panel_params, coord, outline_type="???")


def test_geom_flow_draw_panel_invalid_aes_flow() -> None:
    df = _flow_panel_data()
    coord, panel_params = _coord_panel()
    with pytest.raises(ValueError, match="should be one of"):
        GeomFlow.draw_panel(df, panel_params, coord, aes_flow="weird")


# --------------------------------------------------------------------------- #
# GeomAlluvium.draw_group
# --------------------------------------------------------------------------- #


def _alluvium_group_data(n_axes: int = 3) -> pd.DataFrame:
    """One alluvium across *n_axes* axes (rows), already in lodes form."""
    return pd.DataFrame(
        {
            "x": np.arange(1, n_axes + 1, dtype=float),
            "y": [0.5] * n_axes,
            "ymin": [0.0] * n_axes,
            "ymax": [1.0] * n_axes,
            "knot_pos": [0.25] * n_axes,
            "alluvium": [1] * n_axes,
            "fill": ["red"] * n_axes,
            "alpha": [0.5] * n_axes,
            "colour": ["black"] * n_axes,
            "linewidth": [0.5] * n_axes,
            "linetype": [1] * n_axes,
            "size": [0.5] * n_axes,
            "group": [1] * n_axes,
        }
    )


def test_geom_alluvium_draw_group_default() -> None:
    df = _alluvium_group_data(3)
    coord, panel_params = _coord_panel()
    grob = GeomAlluvium.draw_group(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)
    assert grob.name.startswith("geom_alluvium")
    # outline_type='both' → polygon + line tree.
    assert grob.n_children() == 2


def test_geom_alluvium_draw_group_outline_full() -> None:
    df = _alluvium_group_data(3)
    coord, panel_params = _coord_panel()
    grob = GeomAlluvium.draw_group(df, panel_params, coord, outline_type="full")
    # In full mode the polygon grob is returned directly (no tree wrap).
    assert grob.name.startswith("geom_alluvium")


def test_geom_alluvium_draw_group_outline_upper_lower() -> None:
    for outline_type in ("upper", "lower"):
        df = _alluvium_group_data(3)
        coord, panel_params = _coord_panel()
        grob = GeomAlluvium.draw_group(
            df, panel_params, coord, outline_type=outline_type
        )
        assert isinstance(grob, grid.GTree)
        assert grob.name.startswith("geom_alluvium")


def test_geom_alluvium_draw_group_one_axis() -> None:
    """Single-axis alluvium falls through ``data_to_alluvium`` n==1 branch."""
    df = _alluvium_group_data(1)
    coord, panel_params = _coord_panel()
    grob = GeomAlluvium.draw_group(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)


def test_geom_alluvium_draw_group_segments_clamped() -> None:
    """``segments < 3`` is silently clamped to 3 (R: geom-alluvium.r:142-145)."""
    df = _alluvium_group_data(2)
    coord, panel_params = _coord_panel()
    grob = GeomAlluvium.draw_group(
        df, panel_params, coord, curve_type="linear", segments=1
    )
    assert isinstance(grob, grid.GTree)


def test_geom_alluvium_draw_group_invalid_outline_type() -> None:
    df = _alluvium_group_data(2)
    coord, panel_params = _coord_panel()
    with pytest.raises(ValueError, match="should be one of"):
        GeomAlluvium.draw_group(df, panel_params, coord, outline_type="weird")


def test_geom_alluvium_draw_group_parametric_curves() -> None:
    coord, panel_params = _coord_panel()
    for curve_type in ("linear", "cubic", "quintic", "sine",
                       "arctangent", "sigmoid"):
        df = _alluvium_group_data(3)
        grob = GeomAlluvium.draw_group(
            df, panel_params, coord, curve_type=curve_type, segments=8
        )
        assert isinstance(grob, grid.GTree)


def test_geom_alluvium_setup_data_warns_aes_flow() -> None:
    df = pd.DataFrame(
        {"x": [1, 2], "y": [0.5, 0.5], "ymin": [0.0, 0.0],
         "ymax": [1.0, 1.0], "alluvium": [1, 1]}
    )
    with pytest.warns(UserWarning, match="aes_flow"):
        out = GeomAlluvium.setup_data(df, params={"aes_flow": "forward"})
    assert "knot_pos" in out.columns


def test_geom_alluvium_setup_data_default_knot_pos() -> None:
    df = pd.DataFrame(
        {"x": [1, 2], "y": [0.5, 0.5], "ymin": [0.0, 0.0],
         "ymax": [1.0, 1.0], "alluvium": [1, 1]}
    )
    out = GeomAlluvium.setup_data(df, params={})
    assert pytest.approx(out["knot_pos"].iloc[0]) == 0.25


def test_geom_alluvium_setup_data_warns_inconsistent_aesthetic() -> None:
    """Differentiation aesthetic varies within an alluvium → warning."""
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "y": [0.5, 0.5],
            "ymin": [0.0, 0.0],
            "ymax": [1.0, 1.0],
            "alluvium": [1, 1],  # same alluvium...
            "fill": ["red", "blue"],  # ...but different fill — should warn.
        }
    )
    with pytest.warns(UserWarning, match="differentiation aesthetics"):
        GeomAlluvium.setup_data(df, params={})


# --------------------------------------------------------------------------- #
# GeomLode.draw_panel
# --------------------------------------------------------------------------- #


def _lode_panel_data() -> pd.DataFrame:
    """Three rectangular lodes ready for ``GeomLode$draw_panel``."""
    return pd.DataFrame(
        {
            "x": [1.0, 1.0, 2.0],
            "y": [0.5, 1.5, 0.5],
            "xmin": [1 - 1 / 6, 1 - 1 / 6, 2 - 1 / 6],
            "xmax": [1 + 1 / 6, 1 + 1 / 6, 2 + 1 / 6],
            "ymin": [0.0, 1.0, 0.0],
            "ymax": [1.0, 2.0, 1.0],
            "fill": ["red", "blue", "red"],
            "colour": ["transparent"] * 3,
            "alpha": [0.5] * 3,
            "linewidth": [0.5] * 3,
            "linetype": [1] * 3,
            "size": [0.5] * 3,
        }
    )


def test_geom_lode_draw_panel_basic() -> None:
    df = _lode_panel_data()
    coord, panel_params = _coord_panel()
    grob = GeomLode.draw_panel(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)
    assert grob.name.startswith("geom_lode")
    assert grob.n_children() == 3  # one polygon per row


def test_geom_lode_draw_panel_empty() -> None:
    df = _lode_panel_data().iloc[0:0].copy()
    coord, panel_params = _coord_panel()
    grob = GeomLode.draw_panel(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)
    assert grob.n_children() == 0


def test_geom_lode_setup_data_default_width() -> None:
    df = pd.DataFrame(
        {"x": [1.0, 2.0], "y": [0.5, 0.5], "ymin": [0.0, 0.0], "ymax": [1.0, 1.0]}
    )
    out = GeomLode.setup_data(df, params={})
    assert pytest.approx(out["xmax"].iloc[0] - out["xmin"].iloc[0]) == 1.0 / 3.0


# --------------------------------------------------------------------------- #
# GeomStratum.draw_panel
# --------------------------------------------------------------------------- #


def _stratum_panel_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [1.0, 1.0, 2.0, 2.0],
            "y": [0.5, 1.5, 0.5, 1.5],
            "xmin": [1 - 1 / 6, 1 - 1 / 6, 2 - 1 / 6, 2 - 1 / 6],
            "xmax": [1 + 1 / 6, 1 + 1 / 6, 2 + 1 / 6, 2 + 1 / 6],
            "ymin": [0.0, 1.0, 0.0, 1.0],
            "ymax": [1.0, 2.0, 1.0, 2.0],
            "fill": ["white"] * 4,
            "colour": ["black"] * 4,
            "alpha": [1.0] * 4,
            "linewidth": [0.5] * 4,
            "linetype": [1] * 4,
            "size": [0.5] * 4,
        }
    )


def test_geom_stratum_draw_panel_basic() -> None:
    df = _stratum_panel_data()
    coord, panel_params = _coord_panel()
    grob = GeomStratum.draw_panel(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)
    assert grob.name.startswith("geom_stratum")
    assert grob.n_children() == 4


def test_geom_stratum_draw_panel_empty() -> None:
    df = _stratum_panel_data().iloc[0:0].copy()
    coord, panel_params = _coord_panel()
    grob = GeomStratum.draw_panel(df, panel_params, coord)
    assert isinstance(grob, grid.GTree)
    assert grob.n_children() == 0


# --------------------------------------------------------------------------- #
# Boundary tests for positions_to_flow / data_to_alluvium
# --------------------------------------------------------------------------- #


def test_positions_to_flow_knot_prop_true_scales() -> None:
    """``knot_prop = True`` multiplies kp by ``(x1 - x0)`` (R: geom-flow.r:74)."""
    out = positions_to_flow(
        0.0, 4.0, 0.0, 1.0, 1.0, 2.0, 0.5, 0.25,
        knot_prop=True, curve_type="spline",
        curve_range=None, segments=None,
    )
    # k_fore = [0, 0.5*4, -0.25*4, 0] = [0, 2, -1, 0]
    # x_fore = repeat([0, 4], 2) + k_fore = [0+0, 0+2, 4-1, 4+0] = [0, 2, 3, 4]
    expected_x = np.array([0.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(out["x"].to_numpy()[:4], expected_x)


def test_positions_to_flow_segments_default_48() -> None:
    """``segments=None`` falls back to 48 (R: geom-flow.r:86)."""
    out = positions_to_flow(
        0.0, 1.0, 0.0, 1.0, 0.5, 1.5, 0.2, 0.2,
        knot_prop=True, curve_type="linear",
        curve_range=None, segments=None,
    )
    # 2 sides × (48 + 1) points each → 98 rows.
    assert len(out) == 2 * 49


def test_data_to_alluvium_partial_match_w_column() -> None:
    """Partial-match (R-style $w resolution): when both ``w`` and ``width``
    columns exist, the parametric branch must prefer ``w``.

    R/geom-alluvium.r:260 reads ``data$w`` which (per R partial-match) prefers
    a ``w`` column when present and falls back to ``width``.
    """
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "ymin": [0.0, 0.5],
            "ymax": [1.0, 1.5],
            "width": [0.4, 0.4],   # not used
            "w": [0.2, 0.2],       # used
            "knot_pos": [0.25, 0.25],
        }
    )
    out_w = data_to_alluvium(df, knot_prop=False, curve_type="linear", segments=8)
    df2 = df.drop(columns=["w"])
    out_width = data_to_alluvium(df2, knot_prop=False, curve_type="linear", segments=8)
    # The two outputs differ on x boundaries (0.5*w vs 0.5*width).
    assert not np.allclose(out_w["x"].to_numpy(), out_width["x"].to_numpy())


def test_data_to_alluvium_n_axes_three_xspline_shape() -> None:
    """Three-axis x-spline produces correct rep_pattern length 3+4+3 = 10 / side."""
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "ymin": [0.0, 0.5, 0.25],
            "ymax": [1.0, 1.5, 1.25],
            "width": [1 / 3] * 3,
            "knot_pos": [0.25] * 3,
        }
    )
    out = data_to_alluvium(df, knot_prop=True, curve_type="xspline")
    # rep_pattern = c(3, 4, 3) → 10 per side, 20 total.
    assert len(out) == 20
    # `bound` always 0..0..1..1.
    assert out["bound"].iloc[0] == 0
    assert out["bound"].iloc[-1] == 1


def test_data_to_alluvium_knot_prop_false_xspline() -> None:
    """``knot_prop=False`` skips the d_fore scaling; kp stays unscaled."""
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "ymin": [0.0, 0.5],
            "ymax": [1.0, 1.5],
            "width": [1 / 3, 1 / 3],
            "knot_pos": [0.5, 0.5],
        }
    )
    out_t = data_to_alluvium(df, knot_prop=True, curve_type="xspline")
    out_f = data_to_alluvium(df, knot_prop=False, curve_type="xspline")
    # Different x-coords: unscaled knot_pos applies the raw 0.5 offset.
    assert not np.allclose(out_t["x"].to_numpy(), out_f["x"].to_numpy())


# --------------------------------------------------------------------------- #
# Setup-data param defaulting (covers geom_flow.py:145, 148)
# --------------------------------------------------------------------------- #


def test_geom_flow_setup_data_defaults_when_params_none() -> None:
    df = pd.DataFrame(
        {"x": [1.0, 2.0], "y": [0.5, 0.5], "ymin": [0.0, 0.0], "ymax": [1.0, 1.0]}
    )
    out = GeomFlow.setup_data(df, params={"width": None, "knot_pos": None})
    assert pytest.approx(out["xmax"].iloc[0] - out["xmin"].iloc[0]) == 1.0 / 3.0
    assert pytest.approx(out["knot_pos"].iloc[0]) == 0.25
