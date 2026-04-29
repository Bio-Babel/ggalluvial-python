"""Self-join helper for flow construction (R source: R/self-adjoin.r)."""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["self_adjoin"]


ColRef = Union[str, int]


def _resolve_one(data: pd.DataFrame, ref: ColRef) -> str:
    """1-based int / string -> column name (mirrors ``tidyselect::vars_pull``)."""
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


def _as_str_list(arg: Union[None, str, Sequence[str]]) -> list[str]:
    """Coerce R-style character vector argument to a Python list of names.

    R's ``c("a")`` and ``c("a", "b")`` are both character vectors; on the
    Python side users may pass a bare string for length-1 (analogous to
    ``c("a")``) or a list/tuple for longer vectors.  ``None`` -> ``[]``.
    """
    if arg is None:
        return []
    if isinstance(arg, str):
        return [arg]
    return list(arg)


def self_adjoin(
    data: pd.DataFrame,
    key: ColRef,
    by: Union[None, str, Sequence[str]] = None,
    link: Union[None, str, Sequence[str]] = None,
    keep_x: Union[None, str, Sequence[str]] = None,
    keep_y: Union[None, str, Sequence[str]] = None,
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
    by : str or sequence of str, optional
        Columns to join on, in addition to ``step``.
    link : str or sequence of str, optional
        Columns to suffix and adjoin (each appears twice in the output,
        once with ``suffix[0]`` and once with ``suffix[1]``).
    keep_x : str or sequence of str, optional
        Extra columns to keep on the left (``suffix[0]``-suffixed) side.
    keep_y : str or sequence of str, optional
        Extra columns to keep on the right (``suffix[1]``-suffixed) side.
    suffix : (str, str)
        Suffixes applied to the link columns.

    Returns
    -------
    pandas.DataFrame
        Inner join of two copies of *data* offset by one ``key`` step.
        The ``step`` column is restored to the original ``key`` values
        (and dtype, including factor levels for ``Categorical`` keys).
    """
    key_var = _resolve_one(data, key)
    by = _as_str_list(by)
    link = _as_str_list(link)
    keep_x = _as_str_list(keep_x)
    keep_y = _as_str_list(keep_y)
    sx, sy = suffix

    raw_key = data[key_var]

    # R: ``uniq_key <- sort(unique(data[[key_var]]))`` -- ``sort`` drops NA
    # by default (``na.last = NA``); for factors, ``sort`` orders by level
    # codes and the result inherits the FULL original level set.
    # ``key_num <- match(data[[key_var]], uniq_key)`` -- 1-based positions,
    # NA propagating to NA.
    if isinstance(raw_key.dtype, pd.CategoricalDtype):
        full_categories = raw_key.cat.categories
        is_ordered = raw_key.cat.ordered
        codes = raw_key.cat.codes.to_numpy()  # -1 for NA
        observed_codes = np.unique(codes[codes >= 0])  # sorted ascending
        # Build 1-based step index for each row.
        # R analogue:  match(value, sort(unique(value))).
        position = np.full(len(full_categories), -1, dtype=np.int64)
        for pos, c in enumerate(observed_codes, start=1):
            position[c] = pos
        step_int = np.where(codes >= 0, position[codes], -1)  # -1 sentinel
        key_num = np.where(step_int >= 0, step_int.astype(float), np.nan)
        # uniq_key indexed in 1..len(observed_codes), back to original values.
        uniq_key_values = np.array(
            [full_categories[c] for c in observed_codes], dtype=object
        )
    else:
        full_categories = None
        is_ordered = None
        raw_arr = raw_key.to_numpy()
        na_mask = pd.isna(raw_arr)
        non_na = raw_arr[~na_mask]
        # ``np.unique`` returns sorted unique values; for object/string this
        # mirrors R's ``sort(unique(...))`` on character vectors.
        uniq_key_values = np.unique(non_na) if non_na.size else np.empty(
            0, dtype=raw_arr.dtype
        )
        key_num = np.full(len(raw_arr), np.nan)
        if non_na.size:
            key_num[~na_mask] = (
                np.searchsorted(uniq_key_values, non_na).astype(float) + 1.0
            )

    # R: ``transform(data, step = key_num)[, c("step", by, link, keep.x)]``.
    # ``transform`` appends ``step`` to the data frame; the bracket-select
    # then keeps only the listed columns IN ORDER (and would error on a
    # missing column, matching R's "undefined columns selected" error).
    x = data.copy()
    x["step"] = key_num
    x_cols = ["step"] + by + link + keep_x
    x = x.loc[:, x_cols]

    y = data.copy()
    y["step"] = key_num - 1.0
    y_cols = ["step"] + by + link + keep_y
    y = y.loc[:, y_cols]

    # R: ``dplyr::inner_join(x, y, by = c("step", by), suffix = suffix)``.
    # dplyr's join treats NA == NA (matched), preserves left-table row order,
    # and only suffixes overlapping non-join columns; pandas ``merge`` with
    # ``how = 'inner'`` matches all of these behaviours.
    join_cols = ["step"] + by
    adj = x.merge(y, on=join_cols, how="inner", suffixes=(sx, sy))

    # R: ``adj$step <- uniq_key[adj$step]`` -- index into the (factor or
    # atomic) ``uniq_key`` by the integer step.  NA step -> NA value.  For
    # factor keys the result inherits the FULL original level set.
    step_arr = adj["step"].to_numpy()
    step_na = pd.isna(step_arr)
    safe_int = np.where(step_na, 0, step_arr).astype(np.int64) - 1
    if uniq_key_values.size == 0:
        mapped = np.array([None] * len(step_arr), dtype=object)
    else:
        mapped = uniq_key_values[safe_int]

    if full_categories is not None:
        # Restore original (full) category levels and ordered-ness; NA
        # rows produced by NA-key inputs become NaN in the Categorical.
        adj["step"] = pd.Categorical(
            np.where(step_na, None, mapped),
            categories=full_categories,
            ordered=bool(is_ordered),
        )
    else:
        # Numeric / string atomic key.  Re-apply the NA mask explicitly:
        # ``uniq_key_values[-1]`` (when ``safe_int`` is -1) would otherwise
        # silently substitute the last unique value for NA-step rows.
        if np.issubdtype(mapped.dtype, np.integer) and step_na.any():
            # Promote to float so NaN can be stored.
            out = mapped.astype(float, copy=True)
            out[step_na] = np.nan
            adj["step"] = out
        elif mapped.dtype == object:
            out = np.where(step_na, None, mapped)
            adj["step"] = out
        else:
            out = mapped.astype(mapped.dtype, copy=True)
            if step_na.any():
                out = out.astype(float, copy=False)
                out[step_na] = np.nan
            adj["step"] = out

    return adj.reset_index(drop=True)
