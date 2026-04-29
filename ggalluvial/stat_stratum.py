"""StatStratum + ``stat_stratum()`` (R source: R/stat-stratum.r)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ggplot2_py.aes import Mapping, aes
from ggplot2_py.layer import layer as _layer, remove_missing
from ggplot2_py.stat import Stat

from ._devel import defunct_parameter, deprecate_parameter
from ._options import get_option
from ._utils import COLOR_DIFF_AESTHETICS, TEXT_AESTHETICS
from .alluvial_data import to_lodes_form
from .stat_utils import (
    contiguate,
    cumulate,
    deposit_data,
    distill_fun,
    get_alluvial_type,
    get_axes,
    na_keep,
)

__all__ = ["StatStratum", "stat_stratum"]


def _only(x: Any) -> Any:
    """Single unique value of *x*, else NA-of-its-type (R: ``only`` in stat-stratum.r:287).

    R uses ``unique(x)`` which retains NAs as a distinct element.  A group
    that mixes one non-NA value with NAs therefore has ``length(uniq) == 2``
    and falls through to the NA-of-class branch — preserving the
    "ambiguous → NA" semantics.  We mirror that by calling
    ``pd.unique(s)`` without dropping NAs.
    """
    s = pd.Series(x)
    uniq = pd.unique(s)
    if len(uniq) == 1:
        return uniq[0]
    if pd.api.types.is_integer_dtype(s):
        return pd.NA
    if pd.api.types.is_float_dtype(s):
        return np.nan
    if isinstance(s.dtype, pd.CategoricalDtype):
        return pd.Categorical([np.nan], categories=list(s.cat.categories))[0]
    return np.nan


class StatStratum(Stat):
    """Stratum-position stat (R: ``StatStratum``).

    See :func:`stat_stratum` for the user-facing layer constructor.
    """

    required_aes: tuple[str, ...] = ("x",)

    # R: `default_aes = aes(weight = 1, stratum = NULL, alluvium = NULL)`.
    # `NULL` is encoded as `None` to silence "unknown aesthetic" warnings.
    default_aes: Mapping = aes(weight=1, stratum=None, alluvium=None)

    extra_params: tuple[str, ...] = (
        "na_rm",
        "decreasing",
        "reverse",
        "absolute",
        "discern",
        "distill",
        "negate_strata",
        "infer_label",
        "label_strata",
        "min_y",
        "max_y",
        "min_height",
        "max_height",
    )

    @staticmethod
    def setup_data(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Convert alluvia → lodes, fill ``y`` defaults, and apply NA policy.

        R: ``StatStratum$setup_data`` (stat-stratum.r:103).
        """
        # If `alluvium` not provided, assign each row its own, grouped by `x`.
        if "alluvium" not in data.columns and "x" in data.columns:
            data = data.copy()
            data["alluvium"] = pd.NA
            for xx in data["x"].unique():
                mask = data["x"] == xx
                data.loc[mask, "alluvium"] = np.arange(1, mask.sum() + 1)

        if "y" not in data.columns:
            data = data.copy()
            data["y"] = 1.0
        else:
            data = remove_missing(
                data,
                vars=["y"],
                na_rm=params.get("na_rm", False),
                name="stat_stratum",
                finite=True,
            )

        type_ = get_alluvial_type(data)
        if type_ == "none":
            raise ValueError(
                "Data is not in a recognized alluvial form "
                "(see `help('alluvial-data')` for details)."
            )

        if params.get("na_rm", False):
            data = data.dropna()
        else:
            data = na_keep(data, type_)

        if type_ == "alluvia":
            axis_cols = get_axes(list(data.columns))
            data = to_lodes_form(
                data, axes=axis_cols, discern=params.get("discern", False)
            )
            # Positioning requires numeric `x`.
            data = data.sort_values(
                by=["x", "stratum", "alluvium"], kind="stable"
            ).reset_index(drop=True)
            data["x"] = contiguate(data["x"])
        else:
            discern = params.get("discern", False)
            if discern is not None and discern is not False:
                import warnings

                warnings.warn(
                    "Data is already in lodes format, "
                    "so `discern` will be ignored.",
                    stacklevel=2,
                )

        # Negate strata.
        negate_strata = params.get("negate_strata")
        if negate_strata is not None:
            uniq_strata = pd.unique(data["stratum"])
            if not all(v in uniq_strata for v in negate_strata):
                import warnings

                warnings.warn(
                    "Some values of `negate_strata` are not among strata.",
                    stacklevel=2,
                )
            mask = data["stratum"].isin(negate_strata)
            if mask.any():
                data.loc[mask, "y"] = -data.loc[mask, "y"]

        # Nullify `group` (avoid confusion with geoms).
        if "group" in data.columns:
            data = data.drop(columns=["group"])
        return data

    @staticmethod
    def compute_panel(
        data: pd.DataFrame,
        scales: Any,
        decreasing: Any = None,
        reverse: Any = None,
        absolute: Any = None,
        discern: Any = False,
        distill: Any = "first",
        negate_strata: Any = None,
        infer_label: bool = False,
        label_strata: Any = None,
        min_y: Optional[float] = None,
        max_y: Optional[float] = None,
        min_height: Optional[float] = None,
        max_height: Optional[float] = None,
        **_: Any,
    ) -> pd.DataFrame:
        """Compute stratum positions panel-wide.

        R: ``StatStratum$compute_panel`` (stat-stratum.r:168).
        """
        if decreasing is None:
            decreasing = get_option("decreasing")
        if reverse is None:
            reverse = get_option("reverse")
        if absolute is None:
            absolute = get_option("absolute")

        # Introduce label.
        if label_strata is not None:
            defunct_parameter(
                "label_strata", msg="use `aes(label = after_stat(stratum))`."
            )
            infer_label = bool(label_strata)
        if infer_label:
            deprecate_parameter(
                "infer_label", msg="Use `aes(label = after_stat(stratum))`."
            )
            if "label" not in data.columns:
                data = data.copy()
                data["label"] = data["stratum"]
            else:
                import warnings

                warnings.warn(
                    "Aesthetic `label` is specified, "
                    "so parameter `infer_label` will be ignored.",
                    stacklevel=2,
                )

        # Differentiation aesthetics (in prescribed order).
        diff_aes = [
            a
            for a in (*COLOR_DIFF_AESTHETICS, *TEXT_AESTHETICS)
            if a in data.columns
        ]

        data = data.copy()
        data["yneg"] = data["y"] < 0
        # R: `data$lode <- data$alluvium`.  R then computes `agg_lode` only
        # if ``data$lode`` is non-null *before* the sum-aggregate, but the
        # subsequent `if (! is.null(data$lode))` merge gate runs *after*
        # ``data`` has been replaced by the sum-aggregate (which drops the
        # `lode` column), so the merge never fires and the final result has
        # no ``lode`` column.  We therefore skip the merge entirely.  R
        # still resolves ``distill_fun(distill)`` in this branch (which
        # validates the parameter); we do the same below for parity.

        distill_fun(distill)  # validate the parameter (R parity)

        weight = data.get("weight")
        if "weight" in data.columns:
            data = data.drop(columns=["weight"])
        if weight is None:
            weight_arr = 1
        else:
            weight_arr = weight.to_numpy()
        data["n"] = weight_arr
        data["count"] = data["y"] * weight_arr

        # Aggregate over (x, yneg, stratum):
        by_vars = ["x", "yneg", "stratum"]
        only_vars = list(diff_aes)
        sum_vars = ["y", "n", "count"]

        if only_vars:
            agg_only = (
                data.groupby(by_vars, observed=True, sort=False, dropna=True)[only_vars]
                .agg(_only)
                .reset_index()
            )
        else:
            agg_only = None

        # R's `sum()` propagates NA; pandas' default groupby `.sum()` skips
        # NaNs.  Use ``agg`` with explicit ``skipna=False`` to match.
        agg_sum = (
            data.groupby(by_vars, observed=True, sort=False, dropna=True)[sum_vars]
            .agg(lambda s: s.sum(skipna=False))
            .reset_index()
        )

        result = agg_sum
        if agg_only is not None:
            result = result.merge(agg_only, on=by_vars, how="left")

        # Remove empty lodes.
        result = result[result["y"] != 0].reset_index(drop=True)

        # Define 'deposit' to rank strata vertically.
        result = deposit_data(result, decreasing, reverse, absolute)

        # `prop` for after_stat.
        x_sums = (
            result.groupby("x", observed=True, sort=False, dropna=False)["count"]
            .agg(lambda c: np.nansum(np.abs(c)))
            .to_dict()
        )
        result["prop"] = result["count"] / result["x"].map(x_sums)

        # Sort by deposit (stable).
        result = result.sort_values("deposit", kind="stable").reset_index(drop=True)

        # Compute y bounds.
        result["ycum"] = np.nan
        for xx in result["x"].unique():
            for yn in (False, True):
                mask = (result["x"] == xx) & (result["yneg"] == yn)
                if mask.any():
                    result.loc[mask, "ycum"] = cumulate(
                        result.loc[mask, "y"].to_numpy()
                    )
        result["ymin"] = result["ycum"] - result["y"].abs() / 2
        result["ymax"] = result["ycum"] + result["y"].abs() / 2
        result["y"] = result["ycum"]
        result = result.drop(columns=["yneg", "ycum"])

        # Height restrictions.
        if min_height is not None:
            deprecate_parameter("min_height", "min_y")
            min_y = min_height
        if max_height is not None:
            deprecate_parameter("max_height", "max_y")
            max_y = max_height
        if min_y is not None:
            result = result[result["ymax"] - result["ymin"] >= min_y]
        if max_y is not None:
            result = result[result["ymax"] - result["ymin"] <= max_y]

        return result.reset_index(drop=True)


def stat_stratum(
    mapping: Optional[Mapping] = None,
    data: Any = None,
    *,
    geom: Any = "stratum",
    position: Any = "identity",
    decreasing: Any = None,
    reverse: Any = None,
    absolute: Any = None,
    discern: bool = False,
    distill: Any = "first",
    negate_strata: Any = None,
    infer_label: bool = False,
    label_strata: Any = None,
    min_y: Optional[float] = None,
    max_y: Optional[float] = None,
    min_height: Optional[float] = None,
    max_height: Optional[float] = None,
    na_rm: bool = False,
    show_legend: Optional[bool] = None,
    inherit_aes: bool = True,
    **kwargs: Any,
) -> Any:
    """Stratum-position layer constructor (R: ``stat_stratum``).

    Parameters
    ----------
    mapping, data, geom, position, na_rm, show_legend, inherit_aes
        Same as ggplot2_py layer constructors.
    decreasing, reverse, absolute
        Stratum-ordering controls.  ``None`` defers to package option.
    discern : bool
        Suffix duplicate factor levels across axes when reshaping
        alluvia → lodes.
    distill : str | callable
        How to distill alluvium identity to a single label per stratum.
    negate_strata : sequence | None
        Stratum values to render below the axis (negated ``y``).
    infer_label, label_strata
        Deprecated convenience for ``aes(label = after_stat(stratum))``.
    min_y, max_y, min_height, max_height
        Height-based filters on the rendered strata.
    """
    params: Dict[str, Any] = {
        "decreasing": decreasing,
        "reverse": reverse,
        "absolute": absolute,
        "discern": discern,
        "distill": distill,
        "negate_strata": negate_strata,
        "infer_label": infer_label,
        "label_strata": label_strata,
        "min_y": min_y,
        "max_y": max_y,
        "min_height": min_height,
        "max_height": max_height,
        "na_rm": na_rm,
    }
    params.update(kwargs)
    return _layer(
        stat=StatStratum,
        mapping=mapping,
        data=data,
        geom=geom,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )
