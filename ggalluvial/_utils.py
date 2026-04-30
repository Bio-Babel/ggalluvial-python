"""Internal aesthetic catalogues and small helpers (R source: R/utils.r)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "COLOR_DIFF_AESTHETICS",
    "TEXT_AESTHETICS",
    "DISTILL_VALS",
    "match_arg",
    "most",
    "null_default",
    "or_else",
    "xtfrm",
    "factor_interaction",
]


def match_arg(arg: Any, choices: Sequence[str]) -> str:
    """Equivalent of R ``match.arg(arg, choices)``.

    Implements R's ``pmatch`` semantics: an exact match wins; otherwise a
    unique prefix match is accepted; otherwise (zero or multiple prefix
    matches) ``ValueError`` is raised with R's "should be one of …" wording.
    """
    if not isinstance(arg, str):
        raise TypeError(f"`arg` must be a string; got {type(arg).__name__}")
    if arg in choices:
        return arg
    prefix_hits = [c for c in choices if c.startswith(arg)]
    if len(prefix_hits) == 1:
        return prefix_hits[0]
    quoted = ", ".join(f'"{c}"' for c in choices)
    raise ValueError(f"'arg' should be one of {quoted}")


# Color and differentiation aesthetics (R order preserved).
COLOR_DIFF_AESTHETICS: tuple[str, ...] = (
    "fill",
    "bg",
    "alpha",
    "fg",
    "col",
    "colour",
    "color",
    "lty",
    "linetype",
    "cex",
    "lwd",
    "linewidth",
    "size",
    "pch",
    "shape",
)

# Text aesthetics (R order preserved).
TEXT_AESTHETICS: tuple[str, ...] = (
    "label",
    "vjust",
    "hjust",
    "angle",
    "family",
    "fontface",
    "lineheight",
)

# Named ``distill`` strategies accepted by ``to_alluvia_form`` and
# ``StatAlluvium`` (R: ``distill_fun`` in stat-utils.r and alluvial-data.r;
# kept here so both modules can share the single source of truth without
# the cyclic import that would arise from co-locating it).
DISTILL_VALS: tuple[str, ...] = ("first", "last", "most")


def most(x: Any) -> Any:
    """Return the first modal value of *x* (R: ``most`` in R/utils.r).

    Ties are broken by the order in which values appear in the input,
    matching R's ``which.max(table(factor(x)))[1]``.

    Parameters
    ----------
    x : array-like
        Vector of values.

    Returns
    -------
    Any
        Most-frequent value with first-occurrence tiebreaker.
    """
    s = pd.Series(x)
    if len(s) == 0:
        return None
    counts = s.value_counts(sort=False, dropna=False)
    max_count = counts.max()
    # `value_counts(sort=False)` retains insertion order, so picking the
    # first index whose count equals max preserves R's
    # `which.max(table(factor(x)))[1]` behaviour.
    for value, count in counts.items():
        if count == max_count:
            return value
    return None


def null_default(value: Any, default: Any) -> Any:
    """R's ``%||%``: return *value* if not None, else *default*.

    Treats ``np.nan`` as a sentinel "missing" only for scalar floats so the
    helper still passes through arrays and DataFrames untouched.
    """
    if value is None:
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    return value


# Alias matching R `%||%` operator naming.
or_else = null_default


def xtfrm(x: Any) -> np.ndarray:
    """Numeric transform that preserves rank (R: ``xtfrm``).

    Parameters
    ----------
    x : array-like
        Input vector. Categoricals / factors use category codes; numeric
        passes through; everything else is converted to integer codes via
        :func:`pandas.factorize` after sorting unique values.

    Returns
    -------
    numpy.ndarray
        Float64 array of the same length as *x* whose ordering matches
        R's ``xtfrm`` for the same input.
    """
    s = pd.Series(x)
    if isinstance(s.dtype, pd.CategoricalDtype):
        codes = s.cat.codes.to_numpy().astype(float)
        # R's xtfrm on factor returns integer code (1-based) but only the
        # *order* matters; pandas codes are 0-based unsigned and -1 for NA.
        codes[codes == -1] = np.nan
        return codes + 1.0
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=float, na_value=np.nan)
    # General path — R's ``xtfrm.default`` is
    # ``rank(x, na.last = "keep", ties.method = "min")``.  Tied values get the
    # minimum of their sort positions (e.g. ``c("b","a","a","c") -> 3,1,1,4``)
    # rather than dense rank.
    return s.rank(method="min", na_option="keep").to_numpy(
        dtype=float, na_value=np.nan
    )


def factor_interaction(
    cols: Sequence[Any],
    drop: bool = True,
) -> np.ndarray:
    """Equivalent to R ``interaction(..., drop = TRUE)`` mapped to integer codes.

    R's ``interaction(a, b, c, ...)`` builds a factor whose levels are the
    Cartesian product of the input level lists.  The level grid is
    formed via ``expand.grid(levels(a), levels(b), ...)`` where the
    **first argument varies fastest**.  With ``drop = TRUE``, levels that
    do not occur are removed but the surviving levels keep their grid order.

    Parameters
    ----------
    cols : sequence of array-likes
        One column per factor in the interaction.
    drop : bool
        If True (default), assign integer codes only to combinations that
        actually appear; matches R's ``drop = TRUE``.

    Returns
    -------
    numpy.ndarray
        Integer code per row (1-based to match R), with NaN for rows that
        contain a missing value in any of the inputs.
    """
    if not cols:
        return np.array([], dtype=float)
    df = pd.DataFrame({f"_{i}": pd.Series(c) for i, c in enumerate(cols)})

    # Per-column level lists (factor levels if Categorical; sorted unique values otherwise).
    per_col_levels: list[list[Any]] = []
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            per_col_levels.append(list(s.cat.categories))
        else:
            uniq = pd.unique(s.dropna())
            # R's ``factor()`` coerces mixed-type vectors to character before
            # sorting (R's vectors are homogeneous; cross-type elements are
            # auto-coerced).  Python ``object`` dtype Series may genuinely
            # carry mixed types, so dispatch on dtype: numeric sorts
            # numerically, anything else (including mixed object) sorts
            # by string repr — same outcome as R's character coercion.
            if pd.api.types.is_numeric_dtype(uniq.dtype) and not pd.api.types.is_bool_dtype(uniq.dtype):
                per_col_levels.append(sorted(uniq))
            else:
                per_col_levels.append(sorted(uniq, key=str))

    # Build the full Cartesian level grid in R's order:
    # first arg cycles fastest, last arg slowest.
    n_cols = len(per_col_levels)
    sizes = [len(lvls) for lvls in per_col_levels]
    n_total = 1
    for s in sizes:
        n_total *= s

    full_grid: list[tuple] = []
    indices = [0] * n_cols
    for _ in range(n_total):
        full_grid.append(
            tuple(per_col_levels[i][indices[i]] for i in range(n_cols))
        )
        # Increment indices, first column fastest (R expand.grid order).
        for i in range(n_cols):
            indices[i] += 1
            if indices[i] < sizes[i]:
                break
            indices[i] = 0

    # Code map: full grid first, then drop unused levels preserving order.
    rows = list(df.itertuples(index=False, name=None))
    if drop:
        observed: set[tuple] = set()
        for row in rows:
            if not any(pd.isna(v) for v in row):
                observed.add(row)
        ordered = [combo for combo in full_grid if combo in observed]
    else:
        ordered = full_grid
    codes_map = {row: i + 1 for i, row in enumerate(ordered)}

    result = np.empty(len(df), dtype=float)
    for i, row in enumerate(rows):
        if any(pd.isna(v) for v in row):
            result[i] = np.nan
        else:
            result[i] = codes_map.get(row, np.nan)
    return result
