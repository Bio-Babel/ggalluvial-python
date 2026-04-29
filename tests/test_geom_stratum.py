"""Tests for ``geom_stratum`` (R source: tests/testthat/test-geom-stratum.r).

The R tests are vdiffr (visual snapshot) tests gated on ``On CRAN``.
The structural / contract checks below are the Python equivalent.
"""

from __future__ import annotations

import pandas as pd
import pytest

from ggalluvial.geom_stratum import GeomStratum, geom_stratum


def test_geom_stratum_class_attributes() -> None:
    assert GeomStratum.required_aes == ("x", "y", "ymin", "ymax")
    da = dict(GeomStratum.default_aes)
    assert da["fill"] == "white"
    assert da["colour"] == "black"
    assert da["alpha"] == 1


def test_geom_stratum_setup_data_adds_xmin_xmax() -> None:
    data = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "y": [0.5, 0.5],
            "ymin": [0.0, 0.0],
            "ymax": [1.0, 1.0],
        }
    )
    out = GeomStratum.setup_data(data, params={"width": 1.0 / 3.0})
    assert "xmin" in out.columns
    assert "xmax" in out.columns
    assert pytest.approx(out["xmin"].iloc[0]) == 1.0 - 1.0 / 6.0
    assert pytest.approx(out["xmax"].iloc[0]) == 1.0 + 1.0 / 6.0


def test_geom_stratum_setup_data_default_width() -> None:
    data = pd.DataFrame(
        {"x": [1.0], "y": [0.5], "ymin": [0.0], "ymax": [1.0]}
    )
    out = GeomStratum.setup_data(data, params={})
    assert pytest.approx(out["xmax"].iloc[0] - out["xmin"].iloc[0]) == 1.0 / 3.0


def test_geom_stratum_setup_data_custom_width() -> None:
    data = pd.DataFrame(
        {"x": [0.0], "y": [0.5], "ymin": [0.0], "ymax": [1.0]}
    )
    out = GeomStratum.setup_data(data, params={"width": 1.0})
    assert pytest.approx(out["xmin"].iloc[0]) == -0.5
    assert pytest.approx(out["xmax"].iloc[0]) == 0.5


def test_geom_stratum_constructor_returns_layer() -> None:
    layer = geom_stratum()
    assert hasattr(layer, "geom")
    assert hasattr(layer, "stat")


def test_geom_stratum_registered() -> None:
    from ggplot2_py.geom import Geom

    assert "Stratum" in Geom._registry
    assert Geom._registry["Stratum"] is GeomStratum
    assert Geom._registry["stratum"] is GeomStratum
