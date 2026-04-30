"""Alluvial data shape helpers (R source: R/alluvial-data.r).

Public functions:

* :func:`is_lodes_form` — verify long-form alluvial structure.
* :func:`is_alluvia_form` — verify wide-form alluvial structure.
* :func:`to_lodes_form` — wide → long reshape.
* :func:`to_alluvia_form` — long → wide reshape.

R uses non-standard evaluation (NSE) so callers can pass bare column names.
The Python idiom is string column references; columns are also accepted as
1-based integer indices to match R's positional shorthand.  This is the
single intentional Pythonic adaptation, recorded in ``05_design.md``.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._devel import defunct_parameter
from ._utils import DISTILL_VALS, most

__all__ = [
    "is_lodes_form",
    "is_alluvia_form",
    "to_lodes_form",
    "to_alluvia_form",
]


ColRef = Union[str, int]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _resolve_one(data: pd.DataFrame, ref: ColRef) -> str:
    """Resolve a single column reference (string or 1-based int) to a name.

    Mirrors ``tidyselect::vars_pull``: integers are 1-based and may be
    negative (R-style "all but"); strings must match a column name exactly.
    """
    if isinstance(ref, str):
        if ref not in data.columns:
            raise KeyError(f"Column {ref!r} not found in data.")
        return ref
    if isinstance(ref, (int, np.integer)):
        idx = int(ref)
        cols = list(data.columns)
        if idx == 0:
            raise IndexError("Column index 0 is invalid (R uses 1-based indexing).")
        if idx > 0 and idx <= len(cols):
            return cols[idx - 1]
        if idx < 0 and -idx <= len(cols):
            # R: data[-i] drops i-th column; vars_pull does not allow negatives.
            raise IndexError(
                "Negative column indices are not supported by `vars_pull`."
            )
        raise IndexError(f"Column index {idx} out of range (have {len(cols)} columns).")
    raise TypeError(
        f"Column reference must be a str or int; got {type(ref).__name__}"
    )


def _resolve_many(
    data: pd.DataFrame,
    refs: Iterable[ColRef],
) -> list[str]:
    """Resolve a list of column references to names (preserves order)."""
    refs = list(refs)
    if len(refs) == 0:
        return []
    return [_resolve_one(data, r) for r in refs]


def _data_at_vars(data: pd.DataFrame, vars_: Any) -> list[str]:
    """Equivalent to R ``data_at_vars`` in ``R/alluvial-data.r:311``.

    ``vars_`` may be a list of strings, list of 1-based ints, or a single
    string/int.  Returns a list of resolved column names in input order.
    """
    if isinstance(vars_, (str, int, np.integer)):
        return [_resolve_one(data, vars_)]
    if isinstance(vars_, (list, tuple, np.ndarray, pd.Index, pd.Series)):
        return _resolve_many(data, vars_)
    raise TypeError(
        "`axes` must be a column name, 1-based index, or list thereof; "
        f"got {type(vars_).__name__}"
    )


def _discern_data(
    data: pd.DataFrame,
    axes: Sequence[str],
    sep: str = ".",
) -> pd.DataFrame:
    """Suffix duplicate factor levels across axes (R: ``discern_data``).

    R/alluvial-data.r:292
    """
    list_levels: list[list[str]] = []
    for col in axes:
        s = data[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            list_levels.append([str(v) for v in s.cat.categories.tolist()])
        else:
            list_levels.append(
                [str(v) for v in pd.Categorical(s).categories.tolist()]
            )

    cat_levels = [lvl for sub in list_levels for lvl in sub]
    new_levels = _make_unique(cat_levels)
    i_levels = np.cumsum([0] + [len(s) for s in list_levels])

    out = data.copy()
    for k, col in enumerate(axes):
        s = data[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy()
        else:
            codes = pd.Categorical(s).codes
        # R: axis_levels = as.numeric(as.factor(data[[axes[i]]]))
        # which is 1-based.  pandas codes are 0-based with -1 for NA.
        new_col_values: list[Any] = [None] * len(s)
        level_inds = new_levels[i_levels[k] : i_levels[k + 1]]
        for row_ix, code in enumerate(codes):
            if code < 0:
                new_col_values[row_ix] = np.nan
            else:
                new_col_values[row_ix] = level_inds[code]
        out[col] = new_col_values
    return out


def _make_unique(values: Sequence[str]) -> list[str]:
    """Equivalent to R's ``make.unique``.

    Suffixes duplicates with ``.1``, ``.2``, ... in order, leaving the
    first occurrence untouched.
    """
    counts: dict[str, int] = {}
    out: list[str] = []
    for v in values:
        if v in counts:
            counts[v] += 1
            out.append(f"{v}.{counts[v]}")
        else:
            counts[v] = 0
            out.append(v)
    return out


def _resolve_named_function(name: str) -> Callable[[Any], Any] | None:
    """Resolve *name* to a callable searching numpy → pandas → builtins.

    Mirrors R's ``get(name)`` lookup against the search path; broader than
    the prior hardcoded list.  Returns ``None`` when no match is found.

    Supports R aliases that have different Python names: ``sd`` →
    ``numpy.std``, ``var`` → ``numpy.var``, ``length`` → ``len``,
    ``all`` / ``any`` → builtins, ``prod`` → ``numpy.prod``.
    """
    import builtins as _builtins

    aliases: dict[str, Callable[[Any], Any]] = {
        "sd": lambda s: np.std(s, ddof=1),
        "var": lambda s: np.var(s, ddof=1),
        "length": len,
    }
    if name in aliases:
        return aliases[name]
    for module in (np, pd, _builtins):
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    return None


def _distill_fun(
    distill: Any,
) -> Callable[[Any], Any]:
    """Resolve a ``distill`` argument to a callable (R: ``distill_fun``)."""
    if callable(distill):
        return distill
    if isinstance(distill, str):
        if distill in DISTILL_VALS:
            if distill == "first":
                return lambda s: pd.Series(s).iloc[0]
            if distill == "last":
                return lambda s: pd.Series(s).iloc[-1]
            return most  # "most"
        # R falls through to `get(distill)`, which finds anything on the
        # search path: numpy reductions, pandas aggregations, builtins,
        # and a handful of R-specific aliases.
        fn = _resolve_named_function(distill)
        if fn is not None:
            return fn
        raise ValueError(
            f"Unknown distill name {distill!r}; expected one of "
            f"{DISTILL_VALS}, a callable, or a name resolvable in "
            f"numpy/pandas/builtins."
        )
    raise TypeError("`distill` must be a callable or string name.")


# --------------------------------------------------------------------------- #
# is_lodes_form
# --------------------------------------------------------------------------- #


def is_lodes_form(
    data: pd.DataFrame,
    key: ColRef,
    value: ColRef,
    id: ColRef,
    weight: Optional[ColRef] = None,
    site: Optional[Iterable[ColRef]] = None,
    *,
    logical: bool = True,
    silent: bool = False,
) -> Union[bool, str]:
    """Test whether *data* is in **lodes** form (one row per lode).

    Parameters
    ----------
    data : pandas.DataFrame
        Input data frame.
    key : str | int
        Column encoding the axis.
    value : str | int
        Column encoding the stratum value within each axis.
    id : str | int
        Column linking lodes within an alluvium.
    weight : str | int | None
        Optional numeric column.
    site : sequence of str | int | None
        Optional column(s) to group rows before checking pairings.
    logical : bool
        If False, return a string status; defunct in upstream — calling
        with ``logical=False`` warns and falls through.
    silent : bool
        Suppress informational messages.

    Returns
    -------
    bool | str
        ``True`` if data is in lodes form (or ``"lodes"`` when ``logical=False``).
    """
    if logical is not True:
        defunct_parameter("logical")

    key_var = _resolve_one(data, key)
    value_var = _resolve_one(data, value)
    id_var = _resolve_one(data, id)

    work = data.copy()
    if site is not None:
        site_vars = _data_at_vars(data, site)
        # R: `interaction(data[c(id, site_vars)], drop = FALSE)` builds a
        # factor over the FULL Cartesian product of input factor levels —
        # not just the observed combinations.  Use the shared
        # ``factor_interaction(drop=False)`` helper; falling back to
        # string-tuple coercion would conflate distinct factor values
        # that share a string representation and would skip unobserved
        # levels.
        from ._utils import factor_interaction

        cols = [id_var] + site_vars
        work[id_var] = factor_interaction(
            [work[c] for c in cols], drop=False
        )

    pair = work[[key_var, id_var]]
    if pair.duplicated().any():
        if not silent:
            msg = "Duplicated id-axis pairings"
            if site is not None:
                msg += "."
            else:
                msg += "; should `site` have been specified?"
            warnings.warn(msg, stacklevel=2)
        return False if logical else "none"

    n_pairs = work[key_var].nunique(dropna=False) * work[id_var].nunique(dropna=False)
    if len(work) < n_pairs:
        if not silent:
            warnings.warn(
                "Missing id-axis pairings (at some sites).",
                stacklevel=2,
            )

    if weight is not None:
        weight_var = _resolve_one(data, weight)
        if not pd.api.types.is_numeric_dtype(data[weight_var]):
            if not silent:
                warnings.warn("Lode weights are non-numeric.", stacklevel=2)
            return False if logical else "none"

    return True if logical else "lodes"


# --------------------------------------------------------------------------- #
# is_alluvia_form
# --------------------------------------------------------------------------- #


def is_alluvia_form(
    data: pd.DataFrame,
    *axes_args: ColRef,
    axes: Optional[Iterable[ColRef]] = None,
    weight: Optional[ColRef] = None,
    logical: bool = True,
    silent: bool = False,
) -> Union[bool, str]:
    """Test whether *data* is in **alluvia** form (one row per profile).

    Parameters
    ----------
    data : pandas.DataFrame
        Input frame.
    *axes_args : str | int
        Positional column references — alternative to *axes*.
    axes : sequence of str | int | None
        Explicit axis columns; takes precedence over ``axes_args``.
    weight : str | int | None
        Optional numeric column.
    logical, silent : bool
        See :func:`is_lodes_form`.

    Returns
    -------
    bool | str
        ``True`` if data is in alluvia form (or ``"alluvia"`` when
        ``logical=False``).
    """
    if logical is not True:
        defunct_parameter("logical")

    if weight is None:
        weight_var: Optional[str] = None
    else:
        weight_var = _resolve_one(data, weight)
        if not pd.api.types.is_numeric_dtype(data[weight_var]):
            if not silent:
                warnings.warn("Alluvium weights are non-numeric.", stacklevel=2)
            return False if logical else "none"

    if axes is not None:
        axes_resolved = _data_at_vars(data, axes)
    elif axes_args:
        axes_resolved = _data_at_vars(data, list(axes_args))
    else:
        axes_resolved = [c for c in data.columns if c != weight_var]

    n_alluvia = data[axes_resolved].drop_duplicates().shape[0]
    n_combns = 1
    for col in axes_resolved:
        n_combns *= data[col].nunique(dropna=False)
    if n_alluvia < n_combns:
        if not silent:
            warnings.warn(
                "Missing alluvia for some stratum combinations.",
                stacklevel=2,
            )

    return True if logical else "alluvia"


# --------------------------------------------------------------------------- #
# to_lodes_form
# --------------------------------------------------------------------------- #


def to_lodes_form(
    data: pd.DataFrame,
    *axes_args: ColRef,
    axes: Optional[Iterable[ColRef]] = None,
    key: str = "x",
    value: str = "stratum",
    id: str = "alluvium",
    diffuse: Union[bool, ColRef, Iterable[ColRef]] = False,
    discern: bool = False,
) -> pd.DataFrame:
    """Reshape *data* (alluvia → lodes) by gathering axis columns.

    Parameters
    ----------
    data : pandas.DataFrame
        Input frame in alluvia form.
    *axes_args : str | int
        Positional axis columns (alt. to *axes*).
    axes : sequence of str | int | None
        Explicit axis columns.
    key, value, id : str
        Output column names for axis label, stratum value, and alluvium id.
    diffuse : bool | column-spec | sequence of column-spec
        ``True`` keeps all axis columns alongside the gathered output;
        ``False`` keeps none; a sequence selects specific axis columns to
        keep.  Selected names must be a subset of the axis columns.
    discern : bool
        If ``True``, suffix duplicate factor levels across axes so that
        each stratum value is unique to its axis.

    Returns
    -------
    pandas.DataFrame
        Long-form data with columns ``[<diffuse>..., id, key, value]``,
        where ``key`` is a Categorical with the axis names as levels in
        input order, and ``value`` is a Categorical of strata.
    """
    key_var = key
    value_var = value
    id_var = id

    if axes is not None:
        axes_resolved = _data_at_vars(data, axes)
    elif axes_args:
        axes_resolved = _data_at_vars(data, list(axes_args))
    else:
        axes_resolved = list(data.columns)

    # Validate that the input is alluvia form.
    if not is_alluvia_form(data, axes=axes_resolved, silent=True, logical=True):
        raise ValueError("`data` is not in alluvia form (per `is_alluvia_form`).")

    work = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    work = work.copy()

    # Resolve `diffuse`.
    if isinstance(diffuse, bool):
        diffuse_resolved = list(axes_resolved) if diffuse else []
    else:
        if isinstance(diffuse, (str, int, np.integer)):
            diffuse_resolved = [_resolve_one(work, diffuse)]
        else:
            diffuse_resolved = _resolve_many(work, diffuse)
        for d in diffuse_resolved:
            if d not in axes_resolved:
                raise ValueError("All `diffuse` variables must be `axes` variables.")

    # Combine factor levels.
    cat_levels: list[str] = []
    for col in axes_resolved:
        s = work[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cat_levels.extend([str(v) for v in s.cat.categories])
        else:
            cat_levels.extend([str(v) for v in pd.Categorical(s).categories])

    if len(set(cat_levels)) != len(cat_levels) and discern is None:
        warnings.warn("Some strata appear at multiple axes.", stacklevel=2)

    if discern:
        work = _discern_data(work, axes_resolved)
        strata = _make_unique(cat_levels)
    else:
        # R: `unique(unname(cat_levels))`
        seen: dict[str, None] = {}
        for v in cat_levels:
            seen.setdefault(v, None)
        strata = list(seen.keys())

    # Format data in preparation for `gather()`.
    work[id_var] = np.arange(1, len(work) + 1)
    diffuse_data: Optional[pd.DataFrame] = None
    if diffuse_resolved:
        diffuse_data = work[[id_var] + diffuse_resolved].copy()
    for col in axes_resolved:
        work[col] = work[col].astype(object).where(work[col].notna(), np.nan)
        work[col] = work[col].astype(str).where(work[col].notna(), np.nan)

    # `gather` (= melt).
    other_cols = [c for c in work.columns if c not in axes_resolved]
    melted = work.melt(
        id_vars=other_cols,
        value_vars=axes_resolved,
        var_name=key_var,
        value_name=value_var,
    )
    # `factor_key = TRUE` — preserve axis order.
    melted[key_var] = pd.Categorical(
        melted[key_var], categories=axes_resolved, ordered=False
    )
    # Stratum factor with combined levels.
    melted[value_var] = pd.Categorical(
        melted[value_var], categories=strata, ordered=False
    )

    if diffuse_data is not None:
        # R: merge(diffuse_data, melted, by = id_var, all.x = FALSE, all.y = TRUE)
        # — i.e. right join, preserve `melted` rows, fill in diffused columns.
        # Preserve melted column order; insert diffused columns next to id.
        merged = melted.merge(diffuse_data, on=id_var, how="left", suffixes=("", ""))
        # R's merge column order: by-cols, then x-cols (diffuse), then y-cols (melted).
        ordered_cols = [id_var] + diffuse_resolved + [
            c for c in melted.columns if c != id_var
        ]
        merged = merged[ordered_cols]
        # R: ``merge`` defaults to ``sort=TRUE``, sorting by ``by``.  Use a
        # stable sort so that within-id row order from ``melt`` (i.e. axis
        # order driven by ``factor_key = TRUE``) is preserved.
        merged = merged.sort_values(
            id_var, na_position="last", kind="stable"
        ).reset_index(drop=True)
        return merged

    return melted.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# to_alluvia_form
# --------------------------------------------------------------------------- #


def to_alluvia_form(
    data: pd.DataFrame,
    key: ColRef,
    value: ColRef,
    id: ColRef,
    distill: Union[bool, str, Callable[[Any], Any]] = False,
) -> pd.DataFrame:
    """Reshape *data* (lodes → alluvia) by spreading the key column.

    Parameters
    ----------
    data : pandas.DataFrame
        Input frame in lodes form.
    key : str | int
        Column whose values become new column names.
    value : str | int
        Column whose values populate the new columns.
    id : str | int
        Column linking lodes of the same alluvium.
    distill : bool | str | callable
        Strategy for variables that vary within an ``id``:
        ``False`` drops them with a warning; ``"first"`` keeps the first
        observed value; ``"last"`` keeps the last; ``"most"`` keeps the
        modal value; a callable is applied to the within-id Series.
        ``True`` aborts (matching R: ``stopifnot(is.function(distill))``
        in ``R/alluvial-data.r:266``).

    Returns
    -------
    pandas.DataFrame
        Wide-form data with one row per ``id`` and one column per unique
        ``key`` value.
    """
    key_var = _resolve_one(data, key)
    value_var = _resolve_one(data, value)
    id_var = _resolve_one(data, id)

    if not is_lodes_form(
        data, key=key_var, value=value_var, id=id_var, silent=True, logical=True
    ):
        raise ValueError("`data` is not in lodes form (per `is_lodes_form`).")

    work = data.copy()

    # Identify variables that vary within `id`.
    # R: ``length(unique(data[[id_var]]))`` treats NA as a distinct level.
    # ``Series.nunique()`` defaults to ``dropna=True``; force counting of NA.
    uniq_id = work[id_var].nunique(dropna=False)
    other_cols = [c for c in work.columns if c not in (key_var, value_var)]
    uniq_data = work[other_cols].drop_duplicates()

    distill_fn: Optional[Callable[[Any], Any]] = None
    distill_data: Optional[pd.DataFrame] = None
    if uniq_id != len(uniq_data):
        # Find columns that vary within id.
        within_id_counts = {
            col: work[[id_var, col]].drop_duplicates().shape[0]
            for col in other_cols
            if col != id_var
        }
        distill_vars = [c for c, n in within_id_counts.items() if n > uniq_id]

        # R/alluvial-data.r:251-266: when ``distill = TRUE`` the R code sets
        # ``distill <- "first"`` (a character) and then calls
        # ``stopifnot(is.function(distill))``, which always aborts.  We
        # mirror R's abort exactly.
        if isinstance(distill, bool):
            if distill:
                raise TypeError("is.function(distill) is not TRUE")
            warnings.warn(
                "The following variables vary within `id`s "
                f"and will be dropped: {', '.join(distill_vars)}",
                stacklevel=2,
            )
            distill_resolved: Any = None
        else:
            distill_resolved = distill

        if distill_resolved is not None:
            distill_fn = _distill_fun(distill_resolved)
            warnings.warn(
                f"Distilled variables: {', '.join(distill_vars)}",
                stacklevel=2,
            )
            distill_data = (
                work[[id_var] + distill_vars]
                .groupby(id_var, as_index=False, sort=False)
                .agg(distill_fn)
            )
        work = work.drop(columns=distill_vars)

    # Spread.  Use ``pivot`` (not ``pivot_table``) so that:
    #   * NA values in the index are preserved (R: ``tidyr::spread`` keeps
    #     ``NA`` ids — pandas ``pivot_table`` drops NaN-index by default).
    #   * Output rows are sorted by index (R: ``tidyr::spread`` sorts
    #     alphabetically/by factor level), and pivoted columns are sorted
    #     by key value (or factor level when ``key_var`` is Categorical).
    # ``is_lodes_form`` validates that ``(key_var, id_var)`` pairs are
    # unique, so ``pivot`` is safe (no aggregation needed).
    index_cols = [c for c in work.columns if c not in (key_var, value_var)]
    res = work.pivot(
        index=index_cols, columns=key_var, values=value_var
    ).reset_index()
    # Drop the column-axis name (mimics tidyr::spread).
    res.columns.name = None
    # ``pivot`` places NaN-index rows first; R sorts NA last.
    res = res.sort_values(
        index_cols, na_position="last", kind="stable"
    ).reset_index(drop=True)
    # R ``tidyr::spread`` sorts the pivoted columns by factor level when
    # ``key_var`` is a factor; pandas ``pivot`` preserves observed-input
    # order regardless of dtype.  Reorder to match R when ``key_var`` is
    # Categorical.
    if isinstance(work[key_var].dtype, pd.CategoricalDtype):
        observed_keys = [
            c for c in work[key_var].cat.categories
            if c in res.columns
        ]
        res = res[index_cols + observed_keys]

    if distill_data is not None:
        res = distill_data.merge(res, on=id_var, how="right")
        # R: ``merge`` defaults to ``sort=TRUE``, sorting by ``by``.
        res = res.sort_values(
            id_var, na_position="last", kind="stable"
        ).reset_index(drop=True)

    return res
