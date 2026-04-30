"""Tests for ``geom_utils`` (R source: R/geom-utils.r).

R reference values harvested with ``make_curve_fun(<type>, NA_real_)`` over
``xs = c(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggalluvial.geom_utils import (
    CURVE_TYPES,
    make_curve_fun,
    rect_to_poly,
    unit_arctangent,
    unit_cubic,
    unit_quintic,
    unit_sigmoid,
    unit_sine,
)


XS = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])

R_REF: dict[str, np.ndarray] = {
    "cubic": np.array([0.0, 0.028, 0.15625, 0.5, 0.84375, 0.972, 1.0]),
    "quintic": np.array(
        [0.0, 0.00856, 0.103515625, 0.5, 0.896484375, 0.99144, 1.0]
    ),
    "sine": np.array(
        [
            0.0,
            0.0244717418524232,
            0.1464466094067263,
            0.5,
            0.8535533905932737,
            0.9755282581475768,
            1.0,
        ]
    ),
    "arctangent": np.array(
        [
            0.0,
            0.0234505183537272,
            0.0879119028800902,
            0.5,
            0.9120880971199099,
            0.9765494816462728,
            1.0,
        ]
    ),
    "sigmoid": np.array(
        [
            0.0,
            0.00571822603273192,
            0.04517665973091212,
            0.5,
            0.95482334026908788,
            0.99428177396726791,
            1.0,
        ]
    ),
}


def test_rect_to_poly_shape() -> None:
    poly = rect_to_poly(0.0, 1.0, 2.0, 3.0)
    assert isinstance(poly, pd.DataFrame)
    assert list(poly.columns) == ["y", "x"]
    assert list(poly["x"]) == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert list(poly["y"]) == [3.0, 3.0, 2.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("name", "fn", "ref"),
    [
        ("cubic", unit_cubic, R_REF["cubic"]),
        ("quintic", unit_quintic, R_REF["quintic"]),
        ("sine", unit_sine, R_REF["sine"]),
    ],
)
def test_simple_curves(name: str, fn, ref: np.ndarray) -> None:
    out = fn(XS)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12)


def test_arctangent_default_range() -> None:
    out = unit_arctangent(XS)
    np.testing.assert_allclose(out, R_REF["arctangent"], rtol=0, atol=1e-12)


def test_sigmoid_default_range() -> None:
    out = unit_sigmoid(XS)
    np.testing.assert_allclose(out, R_REF["sigmoid"], rtol=0, atol=1e-12)


def test_curves_endpoints() -> None:
    """Every curve should map 0 → 0 and 1 → 1 exactly."""
    for ct in ("cubic", "quintic", "sine", "arctangent", "sigmoid"):
        fn = make_curve_fun(ct, None)
        np.testing.assert_allclose(fn(np.array([0.0, 1.0])), [0.0, 1.0], atol=1e-12)


def test_make_curve_fun_unknown() -> None:
    with pytest.raises(ValueError, match="should be one of"):
        make_curve_fun("not-a-curve", None)


def test_make_curve_fun_linear_is_identity() -> None:
    fn = make_curve_fun("linear", None)
    np.testing.assert_array_equal(fn(XS), XS)


@pytest.mark.parametrize("ct", CURVE_TYPES)
def test_dispatch_returns_callable(ct: str) -> None:
    fn = make_curve_fun(ct, None)
    assert callable(fn)
    out = fn(XS)
    assert out.shape == XS.shape
