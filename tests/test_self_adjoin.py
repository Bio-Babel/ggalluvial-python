"""Tests for ``self_adjoin`` (R source: R/self-adjoin.r + inst/examples/ex-self-adjoin.r)."""

from __future__ import annotations

import pandas as pd
import pytest

from ggalluvial import load_majors, load_vaccinations
from ggalluvial.self_adjoin import self_adjoin


# --------------------------------------------------------------------------- #
# `majors` round-trip — matches inst/examples/ex-self-adjoin.r
# --------------------------------------------------------------------------- #


def test_majors_self_adjoin_shape_and_columns() -> None:
    majors = load_majors()
    mc = self_adjoin(
        majors,
        key="semester",
        by=["student"],
        link=["semester", "curriculum"],
    )
    # R reference: 70 rows × 6 cols
    assert mc.shape == (70, 6)
    assert set(mc.columns) == {
        "step",
        "student",
        "semester.x",
        "curriculum.x",
        "semester.y",
        "curriculum.y",
    }


def test_majors_self_adjoin_first_three_rows() -> None:
    """Match R reference values from inst/examples/ex-self-adjoin.r."""
    majors = load_majors()
    mc = self_adjoin(
        majors,
        key="semester",
        by=["student"],
        link=["semester", "curriculum"],
    )
    # Sort to match R's deterministic order (R inner_join preserves x's order).
    mc = mc.sort_values(by=["step", "student"], kind="stable").reset_index(drop=True)
    # Step is encoded back to original key — semester is Categorical so use str compare.
    assert str(mc["step"].iloc[0]) == "CURR1"
    assert str(mc["semester.x"].iloc[0]) == "CURR1"
    assert str(mc["semester.y"].iloc[0]) == "CURR3"
    assert mc["curriculum.x"].iloc[0] == "Painting"
    assert mc["curriculum.y"].iloc[0] == "Painting"


# --------------------------------------------------------------------------- #
# `vaccinations` with keep_x / keep_y
# --------------------------------------------------------------------------- #


def test_vaccinations_self_adjoin_keep_x_only() -> None:
    vac = load_vaccinations()
    vs = self_adjoin(
        vac,
        key="survey",
        by=["subject"],
        link=["survey", "response"],
        keep_x=["freq"],
    )
    expected_cols = {
        "step",
        "subject",
        "survey.x",
        "response.x",
        "freq",
        "survey.y",
        "response.y",
    }
    assert set(vs.columns) == expected_cols


def test_vaccinations_self_adjoin_keep_x_and_keep_y() -> None:
    vac = load_vaccinations()
    vs = self_adjoin(
        vac,
        key="survey",
        by=["subject"],
        link=["survey", "response"],
        keep_x=["freq"],
        keep_y=["start_date", "end_date"],
    )
    # Both keep_x and keep_y appear unsuffixed (no overlap with link).
    assert "freq" in vs.columns
    assert "start_date" in vs.columns
    assert "end_date" in vs.columns
    assert "survey.x" in vs.columns
    assert "survey.y" in vs.columns


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #


def test_self_adjoin_minimal_two_rows() -> None:
    df = pd.DataFrame(
        {"k": ["a", "b"], "id": [1, 1], "v": [10, 20]}
    )
    out = self_adjoin(df, key="k", by=["id"], link=["k", "v"])
    assert out.shape == (1, 6)
    assert list(out.columns) == ["step", "id", "k.x", "v.x", "k.y", "v.y"]
    assert out["k.x"].iloc[0] == "a"
    assert out["k.y"].iloc[0] == "b"


def test_self_adjoin_preserves_suffix_argument() -> None:
    df = pd.DataFrame(
        {"k": ["a", "b"], "id": [1, 1], "v": [10, 20]}
    )
    out = self_adjoin(
        df, key="k", by=["id"], link=["v"], suffix=("_lo", "_hi")
    )
    assert "v_lo" in out.columns
    assert "v_hi" in out.columns
