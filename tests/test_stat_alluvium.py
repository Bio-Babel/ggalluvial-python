"""Tests for ``stat_alluvium`` (R source: tests/testthat/test-stat-alluvium.r)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from ggalluvial.stat_alluvium import StatAlluvium, stat_alluvium


def _expand_grid(alluvium: list[str], x: list[int]) -> pd.DataFrame:
    """R: expand.grid(alluvium=letters[1:k], x=1:m) — alluvium varies fastest."""
    rows = [(a, xi) for xi in x for a in alluvium]
    return pd.DataFrame({"alluvium": [r[0] for r in rows], "x": [r[1] for r in rows]})


# --------------------------------------------------------------------------- #
# Test 1 — weights / cement_alluvia
# (port of test-stat-alluvium.r:3-25)
# --------------------------------------------------------------------------- #


def test_stat_alluvium_weights_no_cement() -> None:
    data = _expand_grid(["a", "b", "c"], [1, 2])
    data["stratum"] = ["A", "A", "B", "A", "B", "B"]
    data["y"] = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    data["weight"] = [0.5, 1.0, 1.0, 0.5, 1.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(data, scales=None)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_allclose(
        out["n"].to_numpy(), [0.5, 1.0, 1.0, 0.5, 1.0, 1.0]
    )
    np.testing.assert_allclose(
        out["count"].to_numpy(), [0.5, 1.0, 1.0, 0.5, 1.0, 2.0]
    )
    np.testing.assert_allclose(
        out["prop"].to_numpy(),
        [1 / 5, 2 / 5, 2 / 5, 1 / 7, 2 / 7, 4 / 7],
    )
    assert out["lode"].tolist() == ["a", "b", "c", "a", "b", "c"]
    assert "weight" not in out.columns


def test_stat_alluvium_cement_alluvia() -> None:
    data = _expand_grid(["a", "b", "c"], [1, 2])
    data["stratum"] = ["A", "A", "B", "A", "A", "B"]  # LETTERS[c(1,1,2)] recycled
    data["y"] = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    data["weight"] = [0.5, 1.0, 1.0, 0.5, 1.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(
            data, scales=None, cement_alluvia=True
        )
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_allclose(out["n"].to_numpy(), [1.5, 1.0, 1.5, 1.0])
    np.testing.assert_allclose(
        out["count"].to_numpy(), [1.5, 1.0, 1.5, 2.0]
    )
    np.testing.assert_allclose(
        out["prop"].to_numpy(), [3 / 5, 2 / 5, 3 / 7, 4 / 7]
    )
    assert out["lode"].tolist() == ["a", "c", "a", "c"]


# --------------------------------------------------------------------------- #
# Test 2 — negative values do not flip ordering
# (port of test-stat-alluvium.r:27-47)
# --------------------------------------------------------------------------- #


def test_stat_alluvium_negative_y_default() -> None:
    data = _expand_grid(["a", "b"], [1, 2])
    data["stratum"] = ["A"] * 4
    data["y"] = [-1.0] * 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(data, scales=None)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(), [-0.5, -1.5, -0.5, -1.5]
    )


def test_stat_alluvium_negative_y_absolute_false() -> None:
    data = _expand_grid(["a", "b"], [1, 2])
    data["stratum"] = ["A"] * 4
    data["y"] = [-1.0] * 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(
            data, scales=None, absolute=False
        )
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(), [-0.5, -1.5, -0.5, -1.5]
    )


# --------------------------------------------------------------------------- #
# Test 3 — aes_bind ordering
# (port of test-stat-alluvium.r:49-79)
# --------------------------------------------------------------------------- #


def _make_aes_bind_data() -> pd.DataFrame:
    df = _expand_grid(["a", "b", "c", "d"], [1, 2])
    df["stratum"] = ["A", "A", "B", "B", "B", "B", "B", "A"]  # LETTERS[1:2][c(1,1,2,2,2,2,2,1)]
    df["y"] = [1.0] * 8
    df["fill"] = ["red", "blue", "blue", "blue"] * 2  # recycled
    return df


def test_stat_alluvium_aes_bind_default() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(_make_aes_bind_data(), scales=None)
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(),
        [3.5, 2.5, 0.5, 1.5, 2.5, 1.5, 0.5, 3.5],
    )


def test_stat_alluvium_aes_bind_flows() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(
            _make_aes_bind_data(), scales=None, aes_bind="flows"
        )
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(),
        [2.5, 3.5, 0.5, 1.5, 1.5, 2.5, 0.5, 3.5],
    )


def test_stat_alluvium_aes_bind_alluvia() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(
            _make_aes_bind_data(), scales=None, aes_bind="alluvia"
        )
    out = out.sort_values(["x", "alluvium"]).reset_index(drop=True)
    np.testing.assert_array_equal(
        out["y"].to_numpy(),
        [2.5, 3.5, 0.5, 1.5, 0.5, 2.5, 1.5, 3.5],
    )


# --------------------------------------------------------------------------- #
# Test 4 — zero-total height axes don't error
# (port of test-stat-alluvium.r:92-103)
# --------------------------------------------------------------------------- #


def test_stat_alluvium_zero_total_axis() -> None:
    df = pd.DataFrame(
        {
            "subject": ["A", "A", "B", "B"],
            "x": [1, 2, 1, 2],
            "stratum": pd.Categorical(["a", "b", "b", "a"]),
            "alluvium": [1, 1, 2, 2],
            "y": [0.0, 1.0, 0.0, 2.0],
        }
    )
    # Should not raise.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = StatAlluvium().compute_panel(df, scales=None)
    assert isinstance(out, pd.DataFrame)


# --------------------------------------------------------------------------- #
# Layer constructor + class registration
# --------------------------------------------------------------------------- #


def test_stat_alluvium_constructor_returns_layer() -> None:
    layer = stat_alluvium()
    assert hasattr(layer, "stat")


def test_stat_alluvium_registered() -> None:
    from ggplot2_py.stat import Stat

    assert Stat._registry["Alluvium"] is StatAlluvium
    assert Stat._registry["alluvium"] is StatAlluvium
