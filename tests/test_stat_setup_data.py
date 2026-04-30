"""Tests for ``setup_data`` paths in StatAlluvium / StatFlow / StatStratum.

The R counterparts (``StatAlluvium$setup_data``, ``StatFlow$setup_data``,
``StatStratum$setup_data``) are exercised end-to-end via ``ggplot_build`` in
``tests/testthat/test-stat-*.r``; here we drive them directly so the
alluvia→lodes branch, ``negate_strata`` warning, and ``discern`` warning
paths are covered.

R sources:

* ``R/stat-stratum.r:103`` (``StatStratum$setup_data``)
* ``R/stat-alluvium.r:115`` (``StatAlluvium$setup_data``)
* ``R/stat-flow.r:92``     (``StatFlow$setup_data``)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from ggalluvial.stat_alluvium import StatAlluvium
from ggalluvial.stat_flow import StatFlow
from ggalluvial.stat_stratum import StatStratum, _only


# --------------------------------------------------------------------------- #
# StatStratum.setup_data
# --------------------------------------------------------------------------- #


def _alluvia_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "axis1": pd.Categorical(["A", "B", "A", "B"]),
            "axis2": pd.Categorical(["X", "X", "Y", "Y"]),
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_stat_stratum_setup_data_assigns_alluvium() -> None:
    """When ``alluvium`` is missing, each row gets its own per-x id."""
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = StatStratum.setup_data(df, params={})
    assert "alluvium" in out.columns
    # Two rows per x, ids = [1, 2] each.
    assert sorted(out.loc[out["x"] == 1, "alluvium"].tolist()) == [1, 2]


def test_stat_stratum_setup_data_default_y() -> None:
    """``y`` is filled with 1.0 when absent (R: stat-stratum.r:108-110)."""
    df = pd.DataFrame(
        {"x": [1, 2], "stratum": ["a", "b"], "alluvium": [1, 1]}
    )
    out = StatStratum.setup_data(df, params={})
    assert (out["y"] == 1.0).all()


def test_stat_stratum_setup_data_unrecognized_form_raises() -> None:
    """Data with no ``axis*`` and no triple of (x,stratum,alluvium) raises."""
    df = pd.DataFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
    with pytest.raises(ValueError, match="recognized alluvial form"):
        StatStratum.setup_data(df, params={})


def test_stat_stratum_setup_data_alluvia_to_lodes() -> None:
    out = StatStratum.setup_data(_alluvia_df(), params={})
    # After to_lodes_form, columns include alluvium, x, stratum.
    assert {"alluvium", "x", "stratum"}.issubset(out.columns)
    assert sorted(out["x"].unique().tolist()) == [1, 2]


def test_stat_stratum_setup_data_negate_strata() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    out = StatStratum.setup_data(df, params={"negate_strata": ["b"]})
    # b-rows should have y negated.
    b_rows = out[out["stratum"] == "b"]
    assert (b_rows["y"] == -1.0).all()


def test_stat_stratum_setup_data_negate_strata_unknown_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="negate_strata"):
        StatStratum.setup_data(df, params={"negate_strata": ["nonexistent"]})


def test_stat_stratum_setup_data_lodes_with_discern_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="discern"):
        StatStratum.setup_data(df, params={"discern": True})


def test_stat_stratum_setup_data_drops_group() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
            "group": [1, 1],
        }
    )
    out = StatStratum.setup_data(df, params={})
    assert "group" not in out.columns


def test_stat_stratum_compute_panel_with_label() -> None:
    """``infer_label = True`` populates ``label`` from stratum (deprecated path)."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = StatStratum().compute_panel(df, scales=None, infer_label=True)
    assert "label" in out.columns


def test_stat_stratum_compute_panel_label_already_present_warns() -> None:
    """When ``label`` is already in data, ``infer_label`` is ignored with a warning."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
            "label": ["X", "Y", "Z", "W"],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatStratum().compute_panel(df, scales=None, infer_label=True)
    assert any("infer_label" in str(rec.message) for rec in w)


def test_stat_stratum_compute_panel_min_y_filter() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "alluvium": [1, 2, 1, 2],
            "y": [0.1, 5.0, 0.1, 5.0],
        }
    )
    out = StatStratum().compute_panel(df, scales=None, min_y=1.0)
    # All "a" rows (y=0.1) should be dropped.
    assert (out["ymax"] - out["ymin"] >= 1.0).all()


def test_stat_stratum_compute_panel_max_y_filter() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "alluvium": [1, 2, 1, 2],
            "y": [0.1, 5.0, 0.1, 5.0],
        }
    )
    out = StatStratum().compute_panel(df, scales=None, max_y=1.0)
    assert (out["ymax"] - out["ymin"] <= 1.0).all()


def test_stat_stratum_compute_panel_min_height_deprecation() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatStratum().compute_panel(df, scales=None, min_height=0.5)
    assert any("min_height" in str(rec.message) or "min_y" in str(rec.message)
               for rec in w)


def test_stat_stratum_compute_panel_max_height_deprecation() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatStratum().compute_panel(df, scales=None, max_height=10.0)
    assert any("max_height" in str(rec.message) or "max_y" in str(rec.message)
               for rec in w)


# --------------------------------------------------------------------------- #
# `_only` helper (R: stat-stratum.r:287)
# --------------------------------------------------------------------------- #


def test_only_single_value_returned() -> None:
    assert _only(["a", "a", "a"]) == "a"
    assert _only([1, 1, 1]) == 1


def test_only_mixed_integer_returns_pdNA() -> None:
    out = _only(pd.array([1, 2], dtype="Int64"))
    # mixed integer values -> NA-of-int.
    assert pd.isna(out)


def test_only_mixed_float_returns_nan() -> None:
    out = _only([1.0, 2.0])
    assert np.isnan(out)


def test_only_mixed_categorical_returns_nan() -> None:
    out = _only(pd.Categorical(["a", "b"]))
    assert pd.isna(out)


def test_only_mixed_object_returns_nan() -> None:
    out = _only(["a", "b", "c"])
    assert pd.isna(out)


# --------------------------------------------------------------------------- #
# StatAlluvium.setup_data + setup_params
# --------------------------------------------------------------------------- #


def test_stat_alluvium_setup_data_alluvia_to_lodes() -> None:
    out = StatAlluvium.setup_data(_alluvia_df(), params={})
    assert {"alluvium", "x", "stratum"}.issubset(out.columns)


def test_stat_alluvium_setup_data_default_y() -> None:
    df = pd.DataFrame(
        {"x": [1, 2], "stratum": ["a", "b"], "alluvium": [1, 1]}
    )
    out = StatAlluvium.setup_data(df, params={})
    assert (out["y"] == 1.0).all()


def test_stat_alluvium_setup_data_unrecognized_form_raises() -> None:
    df = pd.DataFrame({"foo": [1, 2], "bar": [3, 4]})
    with pytest.raises(ValueError, match="recognized alluvial form"):
        StatAlluvium.setup_data(df, params={})


def test_stat_alluvium_setup_data_lodes_with_discern_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="discern"):
        StatAlluvium.setup_data(df, params={"discern": True})


def test_stat_alluvium_setup_data_negate_strata() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    out = StatAlluvium.setup_data(df, params={"negate_strata": ["b"]})
    b_rows = out[out["stratum"] == "b"]
    assert (b_rows["y"] == -1.0).all()


def test_stat_alluvium_setup_data_negate_strata_unknown_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="negate_strata"):
        StatAlluvium.setup_data(df, params={"negate_strata": ["zz"]})


def test_stat_alluvium_setup_params_lode_ordering_uniform() -> None:
    """Equal-length lists collapse to a 2-D ndarray (R: stat-alluvium.r:107-114)."""
    params = {"lode_ordering": [[1, 2, 3], [3, 2, 1]]}
    out = StatAlluvium.setup_params(pd.DataFrame(), params=params)
    assert isinstance(out["lode_ordering"], np.ndarray)
    assert out["lode_ordering"].shape == (3, 2)


def test_stat_alluvium_setup_params_lode_ordering_with_none_filled() -> None:
    """``None`` entries are filled with NaN of the inferred length."""
    params = {"lode_ordering": [[1, 2, 3], None]}
    out = StatAlluvium.setup_params(pd.DataFrame(), params=params)
    arr = out["lode_ordering"]
    assert arr.shape == (3, 2)
    assert np.isnan(arr[:, 1]).all()


def test_stat_alluvium_setup_params_lode_ordering_inconsistent_raises() -> None:
    params = {"lode_ordering": [[1, 2, 3], [1, 2]]}
    with pytest.raises(ValueError, match="different lengths"):
        StatAlluvium.setup_params(pd.DataFrame(), params=params)


def test_stat_alluvium_setup_params_drops_none_values() -> None:
    """``setup_params`` strips ``None``-valued params (R: stat-alluvium.r:113)."""
    params = {"a": 1, "b": None, "c": "x"}
    out = StatAlluvium.setup_params(pd.DataFrame(), params=params)
    assert out == {"a": 1, "c": "x"}


# --------------------------------------------------------------------------- #
# StatAlluvium.compute_panel — additional branches
# --------------------------------------------------------------------------- #


def test_stat_alluvium_compute_panel_with_label() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = StatAlluvium().compute_panel(df, scales=None, infer_label=True)
    assert "label" in out.columns


def test_stat_alluvium_compute_panel_label_already_present_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
            "label": ["X", "Y", "Z", "W"],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatAlluvium().compute_panel(df, scales=None, infer_label=True)
    assert any("infer_label" in str(rec.message) for rec in w)


def test_stat_alluvium_aes_bind_logical_deprecated() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["A", "B", "A", "B"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatAlluvium().compute_panel(df, scales=None, aes_bind=True)
    assert any("Logical values of `aes_bind`" in str(rec.message) for rec in w)


def test_stat_alluvium_aes_bind_invalid_raises() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["A", "B", "A", "B"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="should be one of"):
        StatAlluvium().compute_panel(df, scales=None, aes_bind="banana")


def test_stat_alluvium_compute_panel_min_y() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "alluvium": [1, 2, 1, 2],
            "y": [0.1, 5.0, 0.1, 5.0],
        }
    )
    out = StatAlluvium().compute_panel(df, scales=None, min_y=1.0)
    assert (out["ymax"] - out["ymin"] >= 1.0).all()


def test_stat_alluvium_compute_panel_max_y() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "alluvium": [1, 2, 1, 2],
            "y": [0.1, 5.0, 0.1, 5.0],
        }
    )
    out = StatAlluvium().compute_panel(df, scales=None, max_y=1.0)
    assert (out["ymax"] - out["ymin"] <= 1.0).all()


# --------------------------------------------------------------------------- #
# StatFlow.setup_data + edge branches
# --------------------------------------------------------------------------- #


def test_stat_flow_setup_data_alluvia_to_lodes() -> None:
    out = StatFlow.setup_data(_alluvia_df(), params={})
    assert {"alluvium", "x", "stratum"}.issubset(out.columns)


def test_stat_flow_setup_data_default_y() -> None:
    df = pd.DataFrame(
        {"x": [1, 2], "stratum": ["a", "b"], "alluvium": [1, 1]}
    )
    out = StatFlow.setup_data(df, params={})
    assert (out["y"] == 1.0).all()


def test_stat_flow_setup_data_default_stratum_from_alluvium() -> None:
    """When ``stratum`` is absent but ``alluvium`` is present (R: stat-flow.r:99-100)."""
    df = pd.DataFrame(
        {"x": [1, 2], "alluvium": [1, 1], "y": [1.0, 1.0]}
    )
    # Add axis* to make this 'lodes'-detected after stratum is filled.
    out = StatFlow.setup_data(df, params={})
    assert "stratum" in out.columns
    assert (out["stratum"].astype(int) == out["alluvium"].astype(int)).all()


def test_stat_flow_setup_data_unrecognized_form_raises() -> None:
    df = pd.DataFrame({"foo": [1, 2], "bar": [3, 4]})
    with pytest.raises(ValueError, match="recognized alluvial form"):
        StatFlow.setup_data(df, params={})


def test_stat_flow_setup_data_lodes_with_discern_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="discern"):
        StatFlow.setup_data(df, params={"discern": True})


def test_stat_flow_setup_data_negate_strata() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    out = StatFlow.setup_data(df, params={"negate_strata": ["b"]})
    b_rows = out[out["stratum"] == "b"]
    assert (b_rows["y"] == -1.0).all()


def test_stat_flow_setup_data_negate_strata_unknown_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2],
            "stratum": ["a", "a"],
            "alluvium": [1, 1],
            "y": [1.0, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="negate_strata"):
        StatFlow.setup_data(df, params={"negate_strata": ["zz"]})


def test_stat_flow_setup_params_drops_none() -> None:
    out = StatFlow.setup_params(
        pd.DataFrame(), params={"foo": 1, "bar": None, "baz": "x"}
    )
    assert out == {"foo": 1, "baz": "x"}


def test_stat_flow_compute_panel_with_label() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = StatFlow().compute_panel(df, scales=None, infer_label=True)
    assert "label" in out.columns


def test_stat_flow_compute_panel_label_already_present_warns() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
            "label": ["P", "Q", "R", "S"],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatFlow().compute_panel(df, scales=None, infer_label=True)
    assert any("infer_label" in str(rec.message) for rec in w)


def test_stat_flow_aes_bind_logical_deprecated() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["A", "B", "A", "B"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatFlow().compute_panel(df, scales=None, aes_bind=True)
    assert any("Logical values of `aes_bind`" in str(rec.message) for rec in w)


def test_stat_flow_aes_bind_invalid_raises() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["A", "B", "A", "B"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="should be one of"):
        StatFlow().compute_panel(df, scales=None, aes_bind="bogus")


def test_stat_flow_compute_panel_min_y() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "alluvium": [1, 2, 1, 2],
            "y": [0.1, 5.0, 0.1, 5.0],
        }
    )
    out = StatFlow().compute_panel(df, scales=None, min_y=1.0)
    assert (out["ymax"] - out["ymin"] >= 1.0).all()


def test_stat_flow_compute_panel_max_y() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "alluvium": [1, 2, 1, 2],
            "y": [0.1, 5.0, 0.1, 5.0],
        }
    )
    out = StatFlow().compute_panel(df, scales=None, max_y=1.0)
    assert (out["ymax"] - out["ymin"] <= 1.0).all()


def test_stat_flow_compute_panel_with_order() -> None:
    """Order aesthetic exercises the xtfrm sort path (R: stat-flow.r:203-205)."""
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["a", "b", "a", "b"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
            "order": [2, 1, 1, 2],
        }
    )
    out = StatFlow().compute_panel(df, scales=None)
    # No assertion on values — just ensure the pipeline runs.
    assert {"ymin", "ymax", "y"}.issubset(out.columns)


# --------------------------------------------------------------------------- #
# match.arg partial-matching parity (R: ``match.arg`` in stat-flow.r:188 and
# stat-alluvium.r:236; both accept unique-prefix matches like ``"fl"`` -> ``"flows"``).
# --------------------------------------------------------------------------- #


def _aes_bind_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["A", "B", "A", "B"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )


def test_stat_flow_aes_bind_partial_match_fl() -> None:
    """``aes_bind='fl'`` partial-matches ``'flows'`` (R ``match.arg``)."""
    StatFlow().compute_panel(_aes_bind_panel(), scales=None, aes_bind="fl")


def test_stat_flow_aes_bind_partial_match_n() -> None:
    """``aes_bind='n'`` partial-matches ``'none'`` (R ``match.arg``)."""
    StatFlow().compute_panel(_aes_bind_panel(), scales=None, aes_bind="n")


def test_stat_alluvium_aes_bind_partial_match_a() -> None:
    """``aes_bind='a'`` partial-matches ``'alluvia'`` (R ``match.arg``)."""
    StatAlluvium().compute_panel(_aes_bind_panel(), scales=None, aes_bind="a")
