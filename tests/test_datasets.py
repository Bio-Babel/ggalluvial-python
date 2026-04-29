"""Tests for bundled datasets (`load_majors`, `load_vaccinations`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ggalluvial


def test_majors_shape_and_columns() -> None:
    df = ggalluvial.load_majors()
    assert df.shape == (80, 3)
    assert list(df.columns) == ["student", "semester", "curriculum"]


def test_majors_dtypes() -> None:
    df = ggalluvial.load_majors()
    assert pd.api.types.is_integer_dtype(df["student"])
    assert isinstance(df["semester"].dtype, pd.CategoricalDtype)
    assert df["curriculum"].dtype == object


def test_majors_semester_levels() -> None:
    df = ggalluvial.load_majors()
    assert list(df["semester"].cat.categories) == [
        "CURR1",
        "CURR3",
        "CURR5",
        "CURR7",
        "CURR9",
        "CURR11",
        "CURR13",
        "CURR15",
    ]


def test_vaccinations_shape_and_columns() -> None:
    df = ggalluvial.load_vaccinations()
    assert df.shape == (117, 6)
    assert list(df.columns) == [
        "survey",
        "freq",
        "subject",
        "response",
        "start_date",
        "end_date",
    ]


def test_vaccinations_dtypes() -> None:
    df = ggalluvial.load_vaccinations()
    assert isinstance(df["survey"].dtype, pd.CategoricalDtype)
    assert isinstance(df["response"].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_datetime64_any_dtype(df["start_date"])
    assert pd.api.types.is_datetime64_any_dtype(df["end_date"])


def test_vaccinations_response_levels() -> None:
    df = ggalluvial.load_vaccinations()
    assert list(df["response"].cat.categories) == [
        "Missing",
        "Never",
        "Sometimes",
        "Always",
    ]


def test_lazy_module_attribute_returns_dataframe() -> None:
    df = ggalluvial.majors
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (80, 3)


def test_lazy_module_attribute_caches() -> None:
    # Accessing twice returns the same object (cached).
    a = ggalluvial.majors
    b = ggalluvial.majors
    assert a is b


def test_loaders_return_independent_copies() -> None:
    a = ggalluvial.load_majors()
    b = ggalluvial.load_majors()
    assert a is not b
    a.iloc[0, 0] = -999
    assert b.iloc[0, 0] != -999


def test_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError):
        ggalluvial.does_not_exist  # noqa: B018
