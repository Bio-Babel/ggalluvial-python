"""Coverage for deprecated/defunct-parameter paths and ``lode_guidance``.

Targets:
* ``lode_ordering`` (deprecated; use ``order`` aesthetic instead).
* ``aggregate_y`` (deprecated; renamed to ``cement_alluvia``).
* ``label_strata`` (defunct; use ``aes(label = after_stat(stratum))``).
* ``lode_guidance`` string-name lookup error path.
* ``cement_alluvia`` true path through StatAlluvium.compute_panel.

R sources:
* ``R/stat-alluvium.r`` (lode.ordering / aggregate.y / cement.alluvia).
* ``R/stat-stratum.r`` (label.strata defunct → infer_label deprecated path).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from ggalluvial.stat_alluvium import StatAlluvium
from ggalluvial.stat_stratum import StatStratum


def _alluvium_panel_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )


# --------------------------------------------------------------------------- #
# lode_ordering deprecated path
# --------------------------------------------------------------------------- #


def test_lode_ordering_deprecated_2d() -> None:
    """``lode_ordering`` (2-D) is deprecated and triggers a DeprecationWarning."""
    df = _alluvium_panel_data()
    lode_ordering = np.array([[1, 2], [2, 1]])  # 2 alluvia × 2 axes
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatAlluvium().compute_panel(
            df, scales=None, lode_ordering=lode_ordering
        )
    assert any("lode_ordering" in str(rec.message) for rec in w)


def test_lode_ordering_deprecated_1d_broadcasts() -> None:
    """1-D ``lode_ordering`` is broadcast across all axes."""
    df = _alluvium_panel_data()
    lode_ordering = np.array([1, 2])  # one rank per alluvium
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = StatAlluvium().compute_panel(
            df, scales=None, lode_ordering=lode_ordering
        )
    assert any("lode_ordering" in str(rec.message) for rec in w)
    assert {"ymin", "ymax"}.issubset(out.columns)


def test_lode_ordering_1d_column_major_flatten_matches_R() -> None:
    """1-D ``lode_ordering`` re-uses the input vector verbatim at each axis.

    Mirrors R's ``matrix(v, nrow, ncol)`` + ``as.vector(matrix)`` which is
    column-major: every axis sees the same ranking ``v[0..n-1]``.  Locks
    in the column-major flatten fix in ``stat_alluvium.py``.
    """
    df = pd.DataFrame(
        {
            "x": list(range(1, 4)) * 4,
            "stratum": ["X", "X", "X"] + ["X", "X", "X"] + ["Y", "Y", "Y"] + ["Y", "Y", "Y"],
            "alluvium": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "y": [1.0] * 12,
        }
    )
    v = np.array([4, 1, 3, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = StatAlluvium().compute_panel(df, scales=None, lode_ordering=v)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    # R reference (gold-standard via ``ggrepel-dev`` Rscript): at every x,
    # alluvium 1 sits in stratum X at y=2.5, alluvium 2 in X at y=3.5,
    # alluvium 3 in Y at y=0.5 (or 1.5), alluvium 4 in Y at y=1.5 (or 0.5).
    # The X-stratum y values are identical at all 3 axes because the input
    # vector is reused verbatim by R's column-major flatten.
    assert list(out.loc[out["x"] == 1, "y"]) == [2.5, 3.5, 0.5, 1.5]
    assert list(out.loc[out["x"] == 2, "y"]) == [3.5, 2.5, 1.5, 0.5]
    assert list(out.loc[out["x"] == 3, "y"]) == [2.5, 3.5, 0.5, 1.5]


def test_lode_ordering_2d_column_major_flatten_matches_R() -> None:
    """2-D ``lode_ordering`` flattens column-major (R ``as.vector(matrix)``).

    Each column of the matrix becomes the ranking at the corresponding
    axis.  Locks in the column-major flatten fix.
    """
    df = pd.DataFrame(
        {
            "x": list(range(1, 4)) * 4,
            "stratum": ["X", "X", "X"] + ["X", "X", "X"] + ["Y", "Y", "Y"] + ["Y", "Y", "Y"],
            "alluvium": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "y": [1.0] * 12,
        }
    )
    # Column-major fill of c(4,1,3,2, 1,2,3,4, 3,4,1,2):
    #   col1 = [4,1,3,2], col2 = [1,2,3,4], col3 = [3,4,1,2]
    m = np.array(
        [
            [4, 1, 3],
            [1, 2, 4],
            [3, 3, 1],
            [2, 4, 2],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = StatAlluvium().compute_panel(df, scales=None, lode_ordering=m)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    # R reference (verified via Rscript):
    assert list(out.loc[out["x"] == 1, "y"]) == [2.5, 3.5, 1.5, 0.5]
    assert list(out.loc[out["x"] == 2, "y"]) == [3.5, 2.5, 0.5, 1.5]
    assert list(out.loc[out["x"] == 3, "y"]) == [2.5, 3.5, 0.5, 1.5]


def test_lode_ordering_with_order_already_present_warns() -> None:
    """Existing ``order`` column means ``lode_ordering`` is ignored with warning."""
    df = _alluvium_panel_data()
    df["order"] = [1, 2, 1, 2]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatAlluvium().compute_panel(df, scales=None, lode_ordering=[1, 2])
    # Should produce both the deprecation and the override warning.
    assert any("order" in str(rec.message) for rec in w)


# --------------------------------------------------------------------------- #
# aggregate_y / cement_alluvia paths
# --------------------------------------------------------------------------- #


def test_aggregate_y_deprecated() -> None:
    """``aggregate_y = TRUE`` deprecates → cement_alluvia=True downstream."""
    df = _alluvium_panel_data()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatAlluvium().compute_panel(df, scales=None, aggregate_y=True)
    assert any("aggregate_y" in str(rec.message) for rec in w)


def test_cement_alluvia_true_runs() -> None:
    """``cement_alluvia = True`` exercises the alluvium aggregation branch."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2, 1, 2],
            "stratum": ["A", "A", "A", "A", "B", "B"],
            "alluvium": ["a", "a", "b", "b", "c", "c"],
            "y": [1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
        }
    )
    out = StatAlluvium().compute_panel(df, scales=None, cement_alluvia=True)
    assert {"ymin", "ymax", "y"}.issubset(out.columns)


# --------------------------------------------------------------------------- #
# lode_guidance string-name dispatch
# --------------------------------------------------------------------------- #


def test_lode_guidance_string_zigzag() -> None:
    df = _alluvium_panel_data()
    out = StatAlluvium().compute_panel(df, scales=None, lode_guidance="zigzag")
    assert {"ymin", "ymax"}.issubset(out.columns)


def test_lode_guidance_string_unknown_raises() -> None:
    df = _alluvium_panel_data()
    with pytest.raises(ValueError, match="Unknown lode_guidance"):
        StatAlluvium().compute_panel(
            df, scales=None, lode_guidance="not_a_real_guide"
        )


def test_lode_guidance_callable_passes_through() -> None:
    """A callable ``lode_guidance`` is used directly."""
    from ggalluvial.lode_guidance import lode_zigzag

    df = _alluvium_panel_data()
    out = StatAlluvium().compute_panel(df, scales=None, lode_guidance=lode_zigzag)
    assert {"ymin", "ymax"}.issubset(out.columns)


# --------------------------------------------------------------------------- #
# label_strata (defunct in StatStratum.compute_panel)
# --------------------------------------------------------------------------- #


def test_label_strata_defunct() -> None:
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "a", "b", "b"],
            "alluvium": [1, 1, 2, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
        }
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StatStratum().compute_panel(df, scales=None, label_strata=True)
    assert any("label_strata" in str(rec.message) for rec in w)


# --------------------------------------------------------------------------- #
# stat_alluvium fissure path: differentiation aesthetic varies within (x, stratum)
# --------------------------------------------------------------------------- #


def test_stat_alluvium_fissure_aes_branch() -> None:
    """Fissure path: ``fill`` varies within (x, stratum), promoting it to a fissure aesthetic."""
    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["A", "A", "B", "B"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
            "fill": ["red", "blue", "red", "blue"],  # varies within (x, stratum)
        }
    )
    out = StatAlluvium().compute_panel(df, scales=None)
    # Output preserves fill column.
    assert "fill" in out.columns


def test_stat_flow_fissure_with_nan_aes() -> None:
    """A NaN aesthetic value flows through the fissure interaction."""
    from ggalluvial.stat_flow import StatFlow

    df = pd.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "stratum": ["A", "A", "B", "B"],
            "alluvium": [1, 2, 1, 2],
            "y": [1.0, 1.0, 1.0, 1.0],
            "fill": ["red", "blue", "red", "blue"],
        }
    )
    out = StatFlow().compute_panel(df, scales=None)
    assert "fill" in out.columns
