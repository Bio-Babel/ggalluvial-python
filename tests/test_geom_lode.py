"""Tests for ``geom_lode`` (R source: tests/testthat/test-geom-lode.r — vdiffr only)."""

from __future__ import annotations

import pandas as pd
import pytest

from ggalluvial.geom_lode import GeomLode, geom_lode


def test_geom_lode_class_attributes() -> None:
    assert GeomLode.required_aes == ("x", "y", "ymin", "ymax")
    da = dict(GeomLode.default_aes)
    assert da["fill"] == "gray"
    assert da["colour"] == "transparent"
    assert da["alpha"] == 0.5


def test_geom_lode_setup_data_adds_xmin_xmax() -> None:
    data = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "y": [0.5, 0.5],
            "ymin": [0.0, 0.0],
            "ymax": [1.0, 1.0],
        }
    )
    out = GeomLode.setup_data(data, params={"width": 1.0 / 3.0})
    assert pytest.approx(out["xmin"].iloc[0]) == 1.0 - 1.0 / 6.0
    assert pytest.approx(out["xmax"].iloc[0]) == 1.0 + 1.0 / 6.0


def test_geom_lode_constructor_returns_layer() -> None:
    # Override the default `stat="alluvium"` until StatAlluvium is registered
    # (Slice 6).  The unit tests for *this* slice cover `stat="stratum"`.
    layer = geom_lode(stat="stratum")
    assert hasattr(layer, "geom")
    assert hasattr(layer, "stat")


def test_geom_lode_registered() -> None:
    from ggplot2_py.geom import Geom

    assert "Lode" in Geom._registry
    assert Geom._registry["Lode"] is GeomLode
    assert Geom._registry["lode"] is GeomLode
