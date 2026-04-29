"""Helpers shared across the alluvial Stat ggprotos (R source: R/stat-utils.r)."""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._utils import most, xtfrm
from .alluvial_data import (
    is_alluvia_form,
    is_lodes_form,
)

__all__ = [
    "get_axes",
    "get_alluvial_type",
    "na_keep",
    "contiguate",
    "deposit_data",
    "cumulate",
    "distill_fun",
    "DISTILL_VALS",
    "z_order_aes",
]


_AXIS_RE = re.compile(r"^axis(\d*)$")


def get_axes(names: Iterable[str]) -> list[str]:
    """Identify ``axis``-prefixed columns and return them sorted by axis number.

    R: ``get_axes`` (``R/stat-utils.r:4``).

    Parameters
    ----------
    names : iterable of str
        Column names to scan.

    Returns
    -------
    list[str]
        ``axis``-prefixed column names sorted by their numeric suffix
        (with ``"axis"`` itself sorting first because R ``order(..., na.last=FALSE)``).
    """
    names = list(names)
    if len(set(names)) != len(names):
        seen: dict[str, int] = {}
        for n in names:
            seen[n] = seen.get(n, 0) + 1
        dupes = [k for k, c in seen.items() if c > 1]
        raise ValueError(f"Duplicated variables: {', '.join(dupes)}")

    axis_cols: list[tuple[int, Optional[float], str]] = []
    for i, name in enumerate(names):
        m = _AXIS_RE.match(name)
        if m is None:
            continue
        suffix = m.group(1)
        if suffix == "":
            num: Optional[float] = float("nan")
        else:
            num = float(int(suffix))
        axis_cols.append((i, num, name))

    # R order with na.last = FALSE puts NaN first; otherwise ascending.
    def sort_key(item: tuple[int, Optional[float], str]) -> tuple[int, float, int]:
        _, num, _ = item
        is_na = 0 if (num is not None and isinstance(num, float) and np.isnan(num)) else 1
        n = num if (num is not None and not np.isnan(num)) else 0.0
        return (is_na, n, item[0])

    axis_cols.sort(key=sort_key)
    return [c[2] for c in axis_cols]


def get_alluvial_type(data: pd.DataFrame) -> str:
    """Classify *data* as ``"lodes"``, ``"alluvia"``, or ``"none"``.

    R: ``get_alluvial_type`` (``R/stat-utils.r:13``).
    """
    has_x = "x" in data.columns
    has_stratum = "stratum" in data.columns
    has_alluvium = "alluvium" in data.columns

    if has_x or has_stratum or has_alluvium:
        if not (has_x and has_stratum and has_alluvium):
            raise ValueError(
                "Parameters `x`, `stratum`, and `alluvium` are required "
                "for data in lodes form."
            )
        site = ["PANEL"] if "PANEL" in data.columns else None
        if is_lodes_form(
            data,
            key="x",
            value="stratum",
            id="alluvium",
            weight="y" if "y" in data.columns else None,
            site=site,
            silent=True,
        ):
            return "lodes"
        return "none"

    axis_cols = get_axes(list(data.columns))
    if axis_cols:
        if is_alluvia_form(
            data,
            axes=axis_cols,
            weight="y" if "y" in data.columns else None,
            silent=True,
        ):
            return "alluvia"
    return "none"


_NA_LABEL = "<NA>"


def _add_na_level(s: pd.Series) -> pd.Series:
    """Mimic R ``addNA(x, ifany=TRUE)`` for a Categorical Series.

    pandas Categoricals cannot hold ``NaN`` as a category, so the missing
    rows are relabelled with the string ``"<NA>"`` (or a uniquified variant
    if that label already appears among the categories).
    """
    label = _NA_LABEL
    while label in s.cat.categories:
        label = label + "_"
    out = s.cat.add_categories([label])
    out = out.fillna(label)
    return out


def na_keep(data: pd.DataFrame, type_: str) -> pd.DataFrame:
    """Incorporate missing values into factor levels (R: ``na_keep``).

    Parameters
    ----------
    data : pandas.DataFrame
        Mutated copy returned.
    type_ : {"lodes", "alluvia"}
        Form-of-data tag.
    """
    out = data.copy()
    if type_ == "lodes":
        s = out["stratum"]
        if isinstance(s.dtype, pd.CategoricalDtype):
            if s.isna().any():
                out["stratum"] = _add_na_level(s)
        else:
            out["stratum"] = s.fillna("")
    elif type_ == "alluvia":
        for col in get_axes(list(out.columns)):
            s = out[col]
            if s.isna().any():
                if isinstance(s.dtype, pd.CategoricalDtype):
                    out[col] = _add_na_level(s)
                else:
                    out[col] = s.fillna("")
    return out


def contiguate(x: Any) -> np.ndarray:
    """Replace *x* with rank-preserving contiguous integers.

    R: ``contiguate`` (``R/stat-utils.r:60``).

    Returns
    -------
    numpy.ndarray
        1-based integer array of the same length as *x*.
    """
    arr = xtfrm(x)
    sorted_uniq = np.sort(np.unique(arr[~np.isnan(arr)]))
    out = np.empty_like(arr, dtype=float)
    for i, v in enumerate(arr):
        if np.isnan(v):
            out[i] = np.nan
            continue
        idx = int(np.searchsorted(sorted_uniq, v))
        out[i] = idx + 1
    # cast to int when no NaN
    if not np.isnan(out).any():
        return out.astype(int)
    return out


def deposit_data(
    data: pd.DataFrame,
    decreasing: Optional[Any],
    reverse: bool,
    absolute: bool,
) -> pd.DataFrame:
    """Add a 'deposit' column ranking strata vertically.

    R: ``deposit_data`` (``R/stat-utils.r:65``).

    Parameters
    ----------
    data : pandas.DataFrame
        Long-form data with ``x``, ``yneg``, ``stratum``, ``y`` columns.
    decreasing : None | bool
        ``None`` (R's ``NA``) ⇒ rank by ``stratum`` only.  ``True`` /
        ``False`` ⇒ rank by aggregated ``y`` first, then by ``stratum``.
    reverse : bool
        If True, reverse stratum order within sign group.
    absolute : bool
        If True, treat negative ``y`` strata symmetrically (sign-preserved
        sort within their side).

    Returns
    -------
    pandas.DataFrame
        Copy of *data* with a new ``deposit`` column.
    """
    work = data.copy()
    # Pass the original Series (not ``.to_numpy()``) to ``xtfrm`` so a
    # Categorical column's level order is preserved rather than coerced
    # to lexicographic order on the underlying object array.
    if decreasing is None or (isinstance(decreasing, float) and np.isnan(decreasing)):
        deposits = work[["x", "yneg", "stratum"]].drop_duplicates().reset_index(drop=True)
        sign_yneg = deposits["yneg"].astype(int).to_numpy()
        sort_key = (
            xtfrm(deposits["stratum"]) * np.power(-1.0, sign_yneg * absolute + reverse)
        )
        # R: `order(order(x, -yneg, sort_key))`; ``x`` and ``-yneg`` dominate.
        x_sort = xtfrm(deposits["x"])
        # We want ascending x, descending yneg (`-yneg`), then `sort_key`.
        idx = np.lexsort((sort_key, -sign_yneg, x_sort))
        rank = np.empty_like(idx)
        rank[idx] = np.arange(len(idx)) + 1
        deposits["deposit"] = rank
    else:
        agg = (
            work.groupby(["x", "yneg", "stratum"], observed=True, sort=False, dropna=False)
            ["y"].sum().reset_index()
        )
        sign_yneg = agg["yneg"].astype(int).to_numpy()
        decreasing_int = 1 if decreasing else 0
        sort_y = xtfrm(agg["y"]) * np.power(-1.0, sign_yneg * absolute + decreasing_int)
        sort_stratum = (
            xtfrm(agg["stratum"]) * np.power(-1.0, sign_yneg * absolute + reverse)
        )
        x_sort = xtfrm(agg["x"])
        idx = np.lexsort((sort_stratum, sort_y, -sign_yneg, x_sort))
        rank = np.empty_like(idx)
        rank[idx] = np.arange(len(idx)) + 1
        deposits = agg.copy()
        deposits["deposit"] = rank
        deposits = deposits.drop(columns=["y"])

    out = work.merge(deposits, on=["x", "yneg", "stratum"], how="left")
    return out


def cumulate(x: Sequence[float]) -> np.ndarray:
    """Sign-aware partial-cumulative sums centred on each entry.

    R: ``cumulate`` (``R/stat-utils.r:91``).

    Parameters
    ----------
    x : sequence of float
        Same-sign vector (positive or negative; zeroes allowed).

    Returns
    -------
    numpy.ndarray
        Length matches *x*; for positives ``cumsum(x) - x/2``,
        for negatives ``rev(cumsum(rev(x)) - rev(x)/2)``.
    """
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return arr
    if np.all(arr == 0):
        return np.zeros_like(arr)
    signs = set(np.sign(arr[arr != 0]).tolist())
    if signs - {-1.0, 1.0}:
        raise ValueError("`cumulate` expects same-sign non-zero values.")
    if len(signs) > 1:
        raise ValueError("`cumulate` expects same-sign non-zero values.")
    s = signs.pop()
    if s == 1:
        return np.cumsum(arr) - arr / 2.0
    rev = arr[::-1]
    out_rev = np.cumsum(rev) - rev / 2.0
    return out_rev[::-1]


DISTILL_VALS: tuple[str, ...] = ("first", "last", "most")


def distill_fun(distill: Any) -> Callable[[Any], Any]:
    """Resolve ``distill`` (``"first"`` | ``"last"`` | ``"most"`` | callable | name).

    R: ``distill_fun`` (``R/stat-utils.r:105``).  R's fallthrough is
    ``get(distill)``, which finds any function on the search path; the
    Python equivalent searches numpy → pandas → builtins, with R-specific
    aliases (``sd``, ``var``, ``length``).
    """
    if callable(distill):
        return distill
    if isinstance(distill, str):
        if distill == "first":
            return lambda s: pd.Series(s).iloc[0]
        if distill == "last":
            return lambda s: pd.Series(s).iloc[-1]
        if distill == "most":
            return most
        from .alluvial_data import _resolve_named_function

        fn = _resolve_named_function(distill)
        if fn is not None:
            return fn
        raise ValueError(
            f"Please pass either a function or its name to `distill`; got {distill!r}."
        )
    raise TypeError(
        "Please pass either a function or its name to `distill`."
    )


def z_order_aes(
    data: pd.DataFrame,
    aesthetics: Sequence[str],
) -> pd.DataFrame:
    """Order *data* by aesthetics for consistent (reverse) z-ordering.

    R: ``z_order_aes`` (``R/stat-utils.r:123``).
    """
    if "alluvium" not in data.columns or "group" not in data.columns:
        return data
    aes_cols = [a for a in aesthetics if a in data.columns]
    aes_data = data.drop_duplicates(subset=["alluvium", "group"])[
        ["alluvium"] + aes_cols + ["group"]
    ].copy()
    if aes_data.shape[1] == 2:
        # Only `alluvium` + `group`, no aesthetics — passthrough.
        return data
    aes_data = aes_data.sort_values(
        by=aes_cols + ["alluvium"], kind="stable"
    )
    new_groups = pd.unique(aes_data["group"])
    rank = {g: i + 1 for i, g in enumerate(new_groups)}
    out = data.copy()
    out["group"] = out["group"].map(rank)
    out = out.sort_values(by=["x", "group"], kind="stable").reset_index(drop=True)
    return out
