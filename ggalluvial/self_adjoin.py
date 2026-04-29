"""Self-join helper for flow construction (R source: R/self-adjoin.r)."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["self_adjoin"]


ColRef = Union[str, int]


def _resolve_one(data: pd.DataFrame, ref: ColRef) -> str:
    """1-based int / string → column name."""
    if isinstance(ref, str):
        if ref not in data.columns:
            raise KeyError(f"Column {ref!r} not found in data.")
        return ref
    if isinstance(ref, (int, np.integer)):
        idx = int(ref)
        cols = list(data.columns)
        if idx <= 0 or idx > len(cols):
            raise IndexError(f"Column index {idx} out of range.")
        return cols[idx - 1]
    raise TypeError(f"Bad column reference type: {type(ref).__name__}")


def self_adjoin(
    data: pd.DataFrame,
    key: ColRef,
    by: Optional[Sequence[str]] = None,
    link: Optional[Sequence[str]] = None,
    keep_x: Optional[Sequence[str]] = None,
    keep_y: Optional[Sequence[str]] = None,
    suffix: Tuple[str, str] = (".x", ".y"),
) -> pd.DataFrame:
    """Self-join *data* along adjacent values of ``key``.

    Direct port of ``self_adjoin`` (``R/self-adjoin.r:32``).  Used by
    :func:`ggalluvial.geom_flow.geom_flow` to convert lodes-form data
    into pairs of bracket-end coordinates.

    Parameters
    ----------
    data : pandas.DataFrame
        Long-form data (typically the output of ``stat_*$compute_panel``).
    key : str | int
        Column indicating sequential position (e.g. ``"x"``).
    by : sequence of str, optional
        Columns to join on, in addition to ``step``.
    link : sequence of str, optional
        Columns to suffix and adjoin (each appears twice in the output,
        once with ``suffix[0]`` and once with ``suffix[1]``).
    keep_x : sequence of str, optional
        Extra columns to keep on the left (``.x``-suffixed) side.
    keep_y : sequence of str, optional
        Extra columns to keep on the right (``.y``-suffixed) side.
    suffix : (str, str)
        Suffixes applied to the link columns.

    Returns
    -------
    pandas.DataFrame
        Inner join of two copies of *data* offset by one ``key`` step.
    """
    key_var = _resolve_one(data, key)
    by = list(by) if by else []
    link = list(link) if link else []
    keep_x = list(keep_x) if keep_x else []
    keep_y = list(keep_y) if keep_y else []
    sx, sy = suffix

    # Map original key values to integer step.
    # R: `sort(unique(data[[key]]))` uses factor-level order for factors and
    # value order otherwise; mirror via Categorical-aware unique-and-sort.
    raw_key = data[key_var]
    if isinstance(raw_key.dtype, pd.CategoricalDtype):
        observed = raw_key.cat.remove_unused_categories()
        uniq_key = np.array(list(observed.cat.categories), dtype=object)
        key_num_arr = pd.Categorical(
            raw_key, categories=uniq_key, ordered=True
        ).codes + 1
    else:
        uniq_key = np.sort(pd.unique(raw_key))
        # `match()` produces 1-based positions; `searchsorted` produces 0-based.
        key_num_arr = np.searchsorted(uniq_key, raw_key.values) + 1
    key_num = pd.Series(key_num_arr, index=data.index)

    # Build x and y frames.
    x = data.copy()
    x["step"] = key_num.values
    x_cols = ["step"] + by + link + keep_x
    # Deduplicate x_cols while preserving order (link/keep can overlap).
    seen: set[str] = set()
    x_cols_unique: list[str] = []
    for c in x_cols:
        if c not in seen:
            seen.add(c)
            x_cols_unique.append(c)
    x = x.loc[:, [c for c in x_cols_unique if c in x.columns]]

    y = data.copy()
    y["step"] = key_num.values - 1
    y_cols = ["step"] + by + link + keep_y
    seen = set()
    y_cols_unique: list[str] = []
    for c in y_cols:
        if c not in seen:
            seen.add(c)
            y_cols_unique.append(c)
    y = y.loc[:, [c for c in y_cols_unique if c in y.columns]]

    # Inner join with suffix on `link`. Pandas applies suffixes to *all*
    # overlapping non-by columns; restrict overlaps to `link` semantics
    # by renaming `keep_x` / `keep_y` ahead of merge if they collide.
    join_cols = ["step"] + [c for c in by if c in x.columns and c in y.columns]

    # Pandas merge collides on every overlapping non-join column; for
    # `link` we want suffixes ``sx`` / ``sy``, but `keep_x` is only on x and
    # `keep_y` only on y so they don't collide.
    adj = x.merge(y, on=join_cols, how="inner", suffixes=(sx, sy))

    # Map step back to original key values.
    step_int = adj["step"].to_numpy() - 1
    adj["step"] = uniq_key[step_int]
    if isinstance(raw_key.dtype, pd.CategoricalDtype):
        adj["step"] = pd.Categorical(
            adj["step"], categories=uniq_key, ordered=raw_key.cat.ordered
        )

    return adj.reset_index(drop=True)
