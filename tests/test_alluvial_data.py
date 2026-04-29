"""Tests for ``alluvial_data`` (R source: tests/testthat/test-alluvial-data.r)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from ggalluvial.alluvial_data import (
    is_alluvia_form,
    is_lodes_form,
    to_alluvia_form,
    to_lodes_form,
)


# --------------------------------------------------------------------------- #
# is_alluvia_form
# --------------------------------------------------------------------------- #


def test_is_alluvia_form_warns_on_default(titanic_alluvia: pd.DataFrame) -> None:
    # R: expect_message(is_alluvia_form(titanic_alluvia), "[Mm]issing")
    with pytest.warns(UserWarning, match="[Mm]issing"):
        assert is_alluvia_form(titanic_alluvia)


def test_is_alluvia_form_axes_strings(titanic_alluvia: pd.DataFrame) -> None:
    assert is_alluvia_form(titanic_alluvia, axes=["Class", "Sex"]) is True


def test_is_alluvia_form_axes_indices(titanic_alluvia: pd.DataFrame) -> None:
    # R: is_alluvia_form(titanic_alluvia, axes = 1:4)
    assert is_alluvia_form(titanic_alluvia, axes=[1, 2, 3, 4]) is True


def test_is_alluvia_form_positional(titanic_alluvia: pd.DataFrame) -> None:
    # R NSE: is_alluvia_form(titanic_alluvia, Class, Sex, Age)
    # Python idiom: pass column names as strings positionally.
    assert is_alluvia_form(titanic_alluvia, "Class", "Sex", "Age") is True


def test_is_alluvia_form_with_weight_string(titanic_alluvia: pd.DataFrame) -> None:
    assert (
        is_alluvia_form(titanic_alluvia, axes=["Class", "Sex"], weight="Freq") is True
    )


def test_is_alluvia_form_with_weight_index(titanic_alluvia: pd.DataFrame) -> None:
    # R: is_alluvia_form(titanic_alluvia, axes = 1:4, weight = 5)
    assert is_alluvia_form(titanic_alluvia, axes=[1, 2, 3, 4], weight=5) is True


def test_is_alluvia_form_pos_with_weight(titanic_alluvia: pd.DataFrame) -> None:
    assert (
        is_alluvia_form(titanic_alluvia, "Class", "Sex", "Age", weight="Freq") is True
    )


# --------------------------------------------------------------------------- #
# to_lodes_form
# --------------------------------------------------------------------------- #


def test_to_lodes_form_axes_string_vs_index(titanic_alluvia: pd.DataFrame) -> None:
    a = to_lodes_form(titanic_alluvia, axes=["Class", "Sex"])
    b = to_lodes_form(titanic_alluvia, axes=[1, 2])
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False
    )


def test_to_lodes_form_axes_string_vs_positional(
    titanic_alluvia: pd.DataFrame,
) -> None:
    a = to_lodes_form(titanic_alluvia, axes=["Class", "Sex"])
    b = to_lodes_form(titanic_alluvia, "Class", "Sex")
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False
    )


def test_to_lodes_form_diffuse_string_vs_index(
    titanic_alluvia: pd.DataFrame,
) -> None:
    a = to_lodes_form(titanic_alluvia, axes=["Class", "Sex"], diffuse="Class")
    b = to_lodes_form(titanic_alluvia, axes=[1, 2], diffuse=1)
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False
    )


def test_to_lodes_form_diffuse_pos_vs_named(titanic_alluvia: pd.DataFrame) -> None:
    a = to_lodes_form(titanic_alluvia, axes=["Class", "Sex"], diffuse="Class")
    b = to_lodes_form(titanic_alluvia, "Class", "Sex", diffuse="Class")
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False
    )


def test_to_lodes_form_columns(titanic_alluvia: pd.DataFrame) -> None:
    out = to_lodes_form(titanic_alluvia, axes=["Class", "Sex"])
    # Output: id, Survived, Freq, x, stratum (axis name + value)
    assert "alluvium" in out.columns
    assert "x" in out.columns
    assert "stratum" in out.columns
    # `x` is a Categorical with axis names as levels in input order.
    assert isinstance(out["x"].dtype, pd.CategoricalDtype)
    assert list(out["x"].cat.categories) == ["Class", "Sex"]


# --------------------------------------------------------------------------- #
# is_lodes_form
# --------------------------------------------------------------------------- #


def test_is_lodes_form_default_raises(titanic_lodes: pd.DataFrame) -> None:
    # R: expect_error(is_lodes_form(titanic_lodes))
    with pytest.raises(TypeError):
        is_lodes_form(titanic_lodes)  # missing required args


def test_is_lodes_form_string_args(titanic_lodes: pd.DataFrame) -> None:
    assert is_lodes_form(
        titanic_lodes, key="Variable", value="Value", id="Index"
    ) is True


def test_is_lodes_form_index_args(titanic_lodes: pd.DataFrame) -> None:
    # R: is_lodes_form(titanic_lodes, key = 3, value = 4, id = 2)
    assert is_lodes_form(titanic_lodes, key=3, value=4, id=2) is True


def test_is_lodes_form_with_weight_string(titanic_lodes: pd.DataFrame) -> None:
    assert is_lodes_form(
        titanic_lodes, key="Variable", value="Value", id="Index", weight="Freq"
    ) is True


def test_is_lodes_form_with_weight_index(titanic_lodes: pd.DataFrame) -> None:
    assert (
        is_lodes_form(titanic_lodes, key=3, value=4, id=2, weight=1) is True
    )


# --------------------------------------------------------------------------- #
# to_alluvia_form
# --------------------------------------------------------------------------- #


def test_to_alluvia_form_string_vs_index(titanic_lodes: pd.DataFrame) -> None:
    a = to_alluvia_form(titanic_lodes, key="Variable", value="Value", id="Index")
    b = to_alluvia_form(titanic_lodes, key=3, value=4, id=2)
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False
    )


def test_to_alluvia_form_round_trip(titanic_alluvia: pd.DataFrame) -> None:
    # Round trip: alluvia → lodes → alluvia.
    long = to_lodes_form(titanic_alluvia, axes=["Class", "Sex", "Age", "Survived"])
    wide = to_alluvia_form(
        long, key="x", value="stratum", id="alluvium",
    )
    # Stratum columns should round-trip after reordering.
    expected_cols = {"alluvium", "Freq", "Class", "Sex", "Age", "Survived"}
    assert expected_cols.issubset(wide.columns)
    assert wide.shape[0] == titanic_alluvia.shape[0]


def test_to_alluvia_form_distill_true_runs() -> None:
    """Regression: ``distill=True`` succeeds in Python (R aborts via stopifnot).

    R/alluvial-data.r:251-266 sets ``distill <- "first"`` and then calls
    ``stopifnot(is.function(distill))`` which always aborts.  This Python
    port treats ``True`` as a synonym for ``"first"`` and runs the distill
    pipeline through; documented in `08_validation.md` as an intentional
    bug-fix.
    """
    # Build a long-form frame where one non-key column varies within id.
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "b", "c", "d"],
            "id": [1, 1, 2, 2],
            "varies_within_id": ["A", "B", "C", "C"],
        }
    )
    with pytest.warns(UserWarning, match="Distilled"):
        out = to_alluvia_form(df, key="x", value="stratum", id="id", distill=True)
    # `varies_within_id` has been distilled (first value retained per id).
    assert "varies_within_id" in out.columns
    assert out.set_index("id")["varies_within_id"].to_dict() == {1: "A", 2: "C"}


def test_to_alluvia_form_distill_named_function() -> None:
    """``distill='last'`` and any name resolved by stat-utils should work."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 1, 2],
            "stratum": ["a", "b", "c", "d"],
            "id": [1, 1, 2, 2],
            "varies": ["A", "B", "C", "D"],
        }
    )
    with pytest.warns(UserWarning, match="Distilled"):
        out = to_alluvia_form(df, key="x", value="stratum", id="id", distill="last")
    assert out.set_index("id")["varies"].to_dict() == {1: "B", 2: "D"}


# --------------------------------------------------------------------------- #
# Edge cases / additional coverage
# --------------------------------------------------------------------------- #


def test_is_lodes_form_duplicated_pairings_returns_false() -> None:
    df = pd.DataFrame(
        {"axis": ["a", "a", "b"], "stratum": ["x", "x", "y"], "id": [1, 1, 1]}
    )
    with pytest.warns(UserWarning, match="Duplicated"):
        assert is_lodes_form(df, key="axis", value="stratum", id="id") is False


def test_is_lodes_form_non_numeric_weight_returns_false() -> None:
    df = pd.DataFrame(
        {
            "axis": ["a", "b"],
            "stratum": ["x", "y"],
            "id": [1, 1],
            "wt": ["x", "y"],
        }
    )
    with pytest.warns(UserWarning, match="non-numeric"):
        assert is_lodes_form(
            df, key="axis", value="stratum", id="id", weight="wt"
        ) is False


def test_is_alluvia_form_silent_default() -> None:
    df = pd.DataFrame(
        {"a": ["1", "2"], "b": ["x", "y"]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert is_alluvia_form(df, axes=["a", "b"], silent=True) is True
