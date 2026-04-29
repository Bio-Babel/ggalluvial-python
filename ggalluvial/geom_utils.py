"""Geometric helpers (R source: R/geom-utils.r).

Module-private:

* :func:`rect_to_poly` — convert a rectangle to a 5-vertex polygon (closed).
* :func:`unit_cubic`, :func:`unit_quintic`, :func:`unit_sine`,
  :func:`unit_arctangent`, :func:`unit_sigmoid` — parametric ``[0,1] → [0,1]``
  flow curves.
* :func:`make_curve_fun` — dispatch helper for the named curves.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.special import expit as _expit

__all__ = [
    "rect_to_poly",
    "unit_cubic",
    "unit_quintic",
    "unit_sine",
    "unit_arctangent",
    "unit_sigmoid",
    "make_curve_fun",
    "CURVE_TYPES",
]


CURVE_TYPES: tuple[str, ...] = (
    "linear",
    "cubic",
    "quintic",
    "sine",
    "arctangent",
    "sigmoid",
)


def rect_to_poly(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> pd.DataFrame:
    """Convert a rectangle to a closed 5-vertex polygon.

    R: ``rect_to_poly`` in ``R/geom-utils.r:3`` (lifted from
    ``ggplot2::geom_rect``).

    Parameters
    ----------
    xmin, xmax, ymin, ymax : float
        Rectangle corners in native coordinates.

    Returns
    -------
    pandas.DataFrame
        Two-column ``y, x`` DataFrame with five rows describing a closed
        path.  Column order matches R.
    """
    return pd.DataFrame(
        {
            "y": [ymax, ymax, ymin, ymin, ymax],
            "x": [xmin, xmax, xmax, xmin, xmin],
        }
    )


def unit_cubic(x: np.ndarray) -> np.ndarray:
    """Degree-3 polynomial with degree-1 critical endpoints (R: ``unit_cubic``).

    Parameters
    ----------
    x : np.ndarray
        Inputs in ``[0, 1]``.

    Returns
    -------
    np.ndarray
        Same shape; ``3*x**2 - 2*x**3``.
    """
    x = np.asarray(x, dtype=float)
    return 3 * x ** 2 - 2 * x ** 3


def unit_quintic(x: np.ndarray) -> np.ndarray:
    """Degree-5 polynomial with degree-2 critical endpoints (R: ``unit_quintic``).

    Parameters
    ----------
    x : np.ndarray
        Inputs in ``[0, 1]``.

    Returns
    -------
    np.ndarray
        Same shape; ``10*x**3 - 15*x**4 + 6*x**5``.
    """
    x = np.asarray(x, dtype=float)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def unit_sine(x: np.ndarray) -> np.ndarray:
    """Sinusoid with crests at the endpoints (R: ``unit_sine``).

    Parameters
    ----------
    x : np.ndarray
        Inputs in ``[0, 1]``.

    Returns
    -------
    np.ndarray
        ``sin((x - 0.5) * pi) / 2 + 0.5``.
    """
    x = np.asarray(x, dtype=float)
    t = (x - 0.5) * math.pi
    return np.sin(t) / 2.0 + 0.5


def unit_arctangent(
    x: np.ndarray,
    curve_range: Optional[float] = None,
) -> np.ndarray:
    """Inverse-tangent curve compressed from ``[-curve_range, curve_range]``.

    R: ``unit_arctangent`` in ``R/geom-utils.r:22``.

    Parameters
    ----------
    x : np.ndarray
        Inputs in ``[0, 1]``.
    curve_range : float | None
        Extent of the symmetric domain. ``None`` (R's ``NA``) substitutes
        the package default ``2 + sqrt(3)``.

    Returns
    -------
    np.ndarray
        Same shape as *x*.
    """
    if curve_range is None or (isinstance(curve_range, float) and np.isnan(curve_range)):
        curve_range = 2 + math.sqrt(3)
    x = np.asarray(x, dtype=float)
    t = (x - 0.5) * 2 * curve_range
    return np.arctan(t) / 2 / math.atan(curve_range) + 0.5


def unit_sigmoid(
    x: np.ndarray,
    curve_range: Optional[float] = None,
) -> np.ndarray:
    """Sigmoid curve compressed from ``[-curve_range, curve_range]``.

    R: ``unit_sigmoid`` in ``R/geom-utils.r:28``.

    Parameters
    ----------
    x : np.ndarray
        Inputs in ``[0, 1]``.
    curve_range : float | None
        Extent of the symmetric domain. ``None`` substitutes the package
        default ``6``.

    Returns
    -------
    np.ndarray
        Same shape as *x*.
    """
    if curve_range is None or (isinstance(curve_range, float) and np.isnan(curve_range)):
        curve_range = 6.0
    x = np.asarray(x, dtype=float)
    t = (x - 0.5) * 2 * curve_range
    # R: (plogis(t) - plogis(-curve_range)) / diff(plogis(c(-1, 1) * curve_range))
    p_lo = _expit(-curve_range)
    p_hi = _expit(curve_range)
    return (_expit(t) - p_lo) / (p_hi - p_lo)


def make_curve_fun(
    curve_type: str,
    curve_range: Optional[float],
) -> Callable[[np.ndarray], np.ndarray]:
    """Dispatch a named curve type to its ``[0,1] → [0,1]`` callable.

    R: ``make_curve_fun`` in ``R/geom-utils.r:36``.

    Parameters
    ----------
    curve_type : str
        One of :data:`CURVE_TYPES`.
    curve_range : float | None
        Forwarded to :func:`unit_arctangent` / :func:`unit_sigmoid`.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        Function that maps ``[0, 1]`` to ``[0, 1]``.
    """
    if curve_type not in CURVE_TYPES:
        raise ValueError(
            f"`curve_type` must be one of {CURVE_TYPES}; got {curve_type!r}"
        )
    if curve_type == "linear":
        return lambda x: np.asarray(x, dtype=float)
    if curve_type == "cubic":
        return unit_cubic
    if curve_type == "quintic":
        return unit_quintic
    if curve_type == "sine":
        return unit_sine
    if curve_type == "arctangent":
        return lambda x: unit_arctangent(x, curve_range)
    if curve_type == "sigmoid":
        return lambda x: unit_sigmoid(x, curve_range)
    # Unreachable — guarded by the membership test above.
    raise AssertionError("unhandled curve type")
