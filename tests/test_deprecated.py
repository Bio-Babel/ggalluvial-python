"""Tests for the deprecated function aliases (R: R/devel.r)."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

import ggalluvial


def test_is_alluvial_dispatches_to_lodes(titanic_lodes: pd.DataFrame) -> None:
    with pytest.warns(DeprecationWarning, match="is_alluvial"):
        assert (
            ggalluvial.is_alluvial(
                titanic_lodes, key="Variable", value="Value", id="Index"
            )
            is True
        )


def test_is_alluvial_dispatches_to_alluvia(titanic_alluvia: pd.DataFrame) -> None:
    with pytest.warns(DeprecationWarning, match="is_alluvial"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # ignore "Missing alluvia"
            warnings.simplefilter("default", DeprecationWarning)
            assert (
                ggalluvial.is_alluvial(
                    titanic_alluvia, axes=["Class", "Sex"]
                )
                is True
            )


def test_is_alluvial_lodes_alias(titanic_lodes: pd.DataFrame) -> None:
    with pytest.warns(DeprecationWarning, match="is_alluvial_lodes"):
        assert (
            ggalluvial.is_alluvial_lodes(
                titanic_lodes, key="Variable", value="Value", id="Index"
            )
            is True
        )


def test_is_alluvial_alluvia_alias(titanic_alluvia: pd.DataFrame) -> None:
    with pytest.warns(DeprecationWarning, match="is_alluvial_alluvia"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("default", DeprecationWarning)
            assert (
                ggalluvial.is_alluvial_alluvia(
                    titanic_alluvia, axes=["Class", "Sex"]
                )
                is True
            )


def test_to_lodes_alias(titanic_alluvia: pd.DataFrame) -> None:
    with pytest.warns(DeprecationWarning, match="to_lodes"):
        out = ggalluvial.to_lodes(titanic_alluvia, axes=["Class", "Sex"])
    assert isinstance(out, pd.DataFrame)
    assert "stratum" in out.columns


def test_to_alluvia_alias(titanic_lodes: pd.DataFrame) -> None:
    with pytest.warns(DeprecationWarning, match="to_alluvia"):
        out = ggalluvial.to_alluvia(
            titanic_lodes, key="Variable", value="Value", id="Index"
        )
    assert isinstance(out, pd.DataFrame)


def test_is_alluvial_mutex_axes_and_key() -> None:
    df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    with pytest.warns(DeprecationWarning, match="is_alluvial"):
        with pytest.raises(ValueError, match="mutually exclusive"):
            ggalluvial.is_alluvial(df, axes=["a"], key="b", value="c", id="a")
