"""StatFlow + ``stat_flow()`` (R source: R/stat-flow.r)."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ggplot2_py.aes import Mapping, aes
from ggplot2_py.layer import layer as _layer, remove_missing
from ggplot2_py.stat import Stat

from ._devel import deprecate_parameter
from ._options import get_option
from ._utils import COLOR_DIFF_AESTHETICS, TEXT_AESTHETICS, factor_interaction, xtfrm
from .alluvial_data import to_lodes_form
from .stat_stratum import _only
from .stat_utils import (
    contiguate,
    cumulate,
    deposit_data,
    distill_fun,
    get_alluvial_type,
    get_axes,
    na_keep,
    z_order_aes,
)

__all__ = ["StatFlow", "stat_flow"]


def _match_flows(
    data: pd.DataFrame,
    var: str,
    var_col: str,
) -> pd.DataFrame:
    """Spread *var* into ``from``/``to`` columns and recombine via interaction.

    R: ``match_flows`` (stat-flow.r:336).  The R reference returns *var_col*
    as a factor whose level labels are ``paste(link, from, to, sep = ".")``.
    We mirror that with a pandas ``Categorical`` so downstream sorts honour
    the level order while the persisted CSV value is the same label string
    R writes (``"1.-2.-2"`` etc.).

    Parameters
    ----------
    data : pandas.DataFrame
        Long data with columns ``alluvium``, ``link``, ``flow``, *var*.
    var : str
        Source column to spread.
    var_col : str
        Output interaction column name (e.g. ``"adj_deposit"``).
    """
    # Use ``pivot`` (not ``pivot_table``) so missing flow halves stay
    # ``NaN`` instead of being dropped or aggregated.  R's
    # ``tidyr::spread`` likewise preserves NA.  ``pivot`` raises on
    # duplicate (alluvium, link, flow) keys, matching tidyr's error.
    pivot = (
        data[["alluvium", "link", "flow", var]]
        .pivot(index=["alluvium", "link"], columns="flow", values=var)
        .reset_index()
    )
    pivot.columns.name = None
    cols: list[str] = []
    if "from" in pivot.columns:
        cols.append("from")
    if "to" in pivot.columns:
        cols.append("to")
    factor_cols = [pivot["link"]] + [pivot[c] for c in cols]
    codes = factor_interaction(factor_cols, drop=True)

    # Build R-matching factor labels: paste(link, from, to, sep = ".").
    # NaN in any input → NaN code → NaN label.
    def _fmt(v: Any) -> str:
        if pd.isna(v):
            return "NA"
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)

    label_parts = [pivot[c].map(_fmt) for c in (["link"] + cols)]
    labels = label_parts[0]
    for lp in label_parts[1:]:
        labels = labels.str.cat(lp, sep=".")

    # Resolve unique level labels by code so categories match R's
    # ``levels(interaction(..., drop=TRUE))`` ordering.
    code_to_label: Dict[int, str] = {}
    for code, lab in zip(codes, labels):
        if pd.isna(code):
            continue
        c = int(code)
        if c not in code_to_label:
            code_to_label[c] = lab
    ordered_codes = sorted(code_to_label)
    categories = [code_to_label[c] for c in ordered_codes]

    cat_values = [
        pd.NA if pd.isna(c) else code_to_label[int(c)] for c in codes
    ]
    pivot[var_col] = pd.Categorical(cat_values, categories=categories)

    return data.merge(pivot[["alluvium", var_col]], on="alluvium", how="left")


class StatFlow(Stat):
    """Flow-position stat (R: ``StatFlow``)."""

    required_aes: tuple[str, ...] = ("x",)
    optional_aes: tuple[str, ...] = ("order",)
    default_aes: Mapping = aes(weight=1, stratum=None, alluvium=None, order=None)

    extra_params: tuple[str, ...] = (
        "na_rm",
        "decreasing",
        "reverse",
        "absolute",
        "discern",
        "negate_strata",
        "aes_bind",
        "infer_label",
        "min_y",
        "max_y",
    )

    @staticmethod
    def setup_params(data: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Drop None-valued params (R: stat-flow.r:84)."""
        return {k: v for k, v in params.items() if v is not None}

    @staticmethod
    def setup_data(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Convert alluvia → lodes, negate strata (R: stat-flow.r:92)."""
        data = data.copy()
        if "stratum" not in data.columns and "alluvium" in data.columns:
            data["stratum"] = data["alluvium"]

        if "y" not in data.columns:
            data["y"] = 1.0
        else:
            data = remove_missing(
                data,
                vars=["y"],
                na_rm=params.get("na_rm", False),
                name="stat_flow",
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
            data = data.sort_values(
                by=["x", "stratum", "alluvium"], kind="stable"
            ).reset_index(drop=True)
            data["x"] = contiguate(data["x"])
        else:
            discern = params.get("discern", False)
            if discern is not None and discern is not False:
                warnings.warn(
                    "Data is already in lodes format, "
                    "so `discern` will be ignored.",
                    stacklevel=2,
                )

        negate_strata = params.get("negate_strata")
        if negate_strata is not None:
            uniq_strata = pd.unique(data["stratum"])
            if not all(v in uniq_strata for v in negate_strata):
                warnings.warn(
                    "Some values of `negate_strata` are not among strata.",
                    stacklevel=2,
                )
            mask = data["stratum"].isin(negate_strata)
            if mask.any():
                data.loc[mask, "y"] = -data.loc[mask, "y"]

        return data

    @staticmethod
    def compute_panel(
        data: pd.DataFrame,
        scales: Any = None,
        decreasing: Any = None,
        reverse: Any = None,
        absolute: Any = None,
        discern: Any = False,
        distill: Any = "first",
        negate_strata: Any = None,
        aes_bind: Any = None,
        infer_label: bool = False,
        min_y: Optional[float] = None,
        max_y: Optional[float] = None,
        **_: Any,
    ) -> pd.DataFrame:
        """Compute flow positions panel-wide (R: stat-flow.r:149)."""
        if decreasing is None:
            decreasing = get_option("decreasing")
        if reverse is None:
            reverse = get_option("reverse")
        if absolute is None:
            absolute = get_option("absolute")
        if aes_bind is None:
            aes_bind = get_option("aes_bind")

        if infer_label:
            deprecate_parameter(
                "infer_label", msg="Use `aes(label = after_stat(lode))`."
            )
            if "label" not in data.columns:
                data = data.copy()
                data["label"] = data["alluvium"]
            else:
                warnings.warn(
                    "Aesthetic `label` is specified, "
                    "so parameter `infer_label` will be ignored.",
                    stacklevel=2,
                )

        diff_aes = [
            a
            for a in (*COLOR_DIFF_AESTHETICS, *TEXT_AESTHETICS)
            if a in data.columns
        ]

        if aes_bind is not None:
            if isinstance(aes_bind, bool):
                # R sets ``aes.bind.rep <- if (aes.bind) "flow" else "none"``
                # and immediately ``match.arg`` partial-matches ``"flow"`` to
                # ``"flows"``.  Mirror that here so the warning text reads
                # the same as R but the canonical value matches the choices
                # below.
                rep = "flow" if aes_bind else "none"
                warnings.warn(
                    "Logical values of `aes_bind` are deprecated; "
                    f"replacing {aes_bind} with '{rep}'.",
                    stacklevel=2,
                )
                aes_bind = "flows" if rep == "flow" else rep
            if aes_bind not in ("none", "flows", "alluvia"):
                raise ValueError(
                    f"`aes_bind` must be 'none' / 'flows' / 'alluvia'; got {aes_bind!r}"
                )
            if aes_bind == "alluvia":
                warnings.warn(
                    "`aes_bind = 'alluvia'` only available for `geom_alluvium()`; "
                    "changing to 'flows'.",
                    stacklevel=2,
                )
                aes_bind = "flows"

        data = data.copy()
        data["yneg"] = data["y"] < 0
        data["lode"] = data["alluvium"]
        distill_fn = distill_fun(distill)

        # R/stat-flow.r:203-204 gates the order transform on
        # ``! is.null(data$order)`` only; an all-NA ``order`` column is
        # still consulted in the lode-sort key.  Match that.
        if "order" in data.columns:
            order_arr = xtfrm(data["order"])
            sign = data["yneg"].astype(int).to_numpy() * absolute + reverse
            data["order"] = order_arr * np.power(-1.0, sign)

        # Define 'deposit' to rank strata vertically.
        data = deposit_data(data, decreasing, reverse, absolute)

        # Identify fissures: aesthetics whose value varies within (x, stratum).
        n_lodes = data[["x", "stratum"]].drop_duplicates().shape[0]
        fissure_aes = [
            a
            for a in diff_aes
            if data[["x", "stratum", a]].drop_duplicates().shape[0] > n_lodes
        ]
        if not fissure_aes:
            data["fissure"] = 1
        else:
            # R: ``as.integer(interaction(data[, rev(fissure_aes)], drop=TRUE))
            # * (-1) ^ (data$yneg * absolute + reverse)``.  R's ``as.integer``
            # on a missing factor preserves NA; the cheap ``astype(int)``
            # raises (or produces garbage) on NaN.  Stay in float so NaN
            # passes through unchanged.
            interaction_codes = factor_interaction(
                [data[a] for a in reversed(fissure_aes)], drop=True
            )
            sign = data["yneg"].astype(int).to_numpy() * absolute + reverse
            data["fissure"] = interaction_codes * np.power(-1.0, sign)

        # Stack to flow halves.
        ran_x = (data["x"].min(), data["x"].max())
        uniq_x = sorted(data["x"].unique())
        data["alluvium"] = contiguate(data["alluvium"])
        alluvium_max = int(data["alluvium"].max())

        # Map x value → integer position (1-based).
        x_to_pos = {x: i + 1 for i, x in enumerate(uniq_x)}

        upper = data[data["x"] != ran_x[1]].copy()
        upper["alluvium"] = upper["alluvium"] + alluvium_max * (
            upper["x"].map(x_to_pos) - 1
        )
        upper["link"] = upper["x"].map(x_to_pos)
        upper["flow"] = pd.Categorical(
            ["from"] * len(upper), categories=["from", "to"]
        )

        lower = data[data["x"] != ran_x[0]].copy()
        lower["alluvium"] = lower["alluvium"] + alluvium_max * (
            lower["x"].map(x_to_pos) - 2
        )
        lower["link"] = lower["x"].map(x_to_pos) - 1
        lower["flow"] = pd.Categorical(
            ["to"] * len(lower), categories=["from", "to"]
        )

        # Re-create matching alluvium codes by stacking.
        data = pd.concat([upper, lower], ignore_index=True)

        # Match flows.
        lnk_vars = [v for v in ("deposit", "order", "fissure") if v in data.columns]
        adj_vars = [f"adj_{v}" for v in lnk_vars]
        for v, av in zip(lnk_vars, adj_vars):
            data = _match_flows(data, v, av)

        # Designate flow pairings the alluvia.
        # `factor_interaction` returns float with NaN for combinations that
        # contain a missing factor; preserve NaN by using pandas' nullable
        # Int64 dtype rather than casting to a numpy integer (which would
        # turn NaN into a sentinel).
        alluvium_codes = factor_interaction(
            [data[a] for a in adj_vars], drop=True
        )
        data["alluvium"] = pd.array(alluvium_codes, dtype="Int64")

        # Initiate count / n / weight.
        weight = data.get("weight")
        if "weight" in data.columns:
            data = data.drop(columns=["weight"])
        if weight is None:
            weight_arr = 1
        else:
            weight_arr = weight.to_numpy()
        data["n"] = weight_arr
        data["count"] = data["y"] * weight_arr

        # Aggregate over (alluvium, x, yneg, stratum, deposit, order, fissure,
        # link, flow, adj_*).
        by_vars = [
            v
            for v in (
                "alluvium",
                "x",
                "yneg",
                "stratum",
                "deposit",
                "order",
                "fissure",
                "link",
                "flow",
                *adj_vars,
            )
            if v in data.columns
        ]
        sum_vars = ["y", "n", "count"]

        # Aggregate "lode" via distill_fn.
        agg_lode = (
            data.groupby(by_vars, observed=True, sort=False, dropna=False)["lode"]
            .agg(distill_fn)
            .reset_index()
        )

        only_vars = list(diff_aes)
        agg_only = None
        if only_vars:
            agg_only = (
                data.groupby(by_vars, observed=True, sort=False, dropna=False)[
                    only_vars
                ]
                .agg(_only)
                .reset_index()
            )

        # `sum(na.rm = TRUE)` — pandas `.sum()` defaults to `skipna=True`.
        data = (
            data.groupby(by_vars, observed=True, sort=False, dropna=False)[sum_vars]
            .sum()
            .reset_index()
        )
        data = data.merge(agg_lode, on=by_vars, how="left")
        if agg_only is not None:
            data = data.merge(agg_only, on=by_vars, how="left")

        # Group = alluvium for grob control downstream.
        data["group"] = data["alluvium"]

        # `prop` for after_stat.
        x_sums = (
            data.groupby("x", observed=True, sort=False, dropna=False)["count"]
            .agg(lambda c: np.nansum(np.abs(c)))
            .to_dict()
        )
        data["prop"] = data["count"] / data["x"].map(x_sums)

        # Sort.  R/stat-flow.r:297 gates ``order`` purely on column
        # presence; rely on stable sort for NaNs.
        sort_fields: list[str] = ["link", "x", "deposit"]
        if "order" in data.columns:
            sort_fields.append("order")
        if aes_bind == "flows" and "adj_fissure" in data.columns:
            sort_fields.append("adj_fissure")
        if "adj_deposit" in data.columns:
            sort_fields.append("adj_deposit")
        sort_fields.extend(["alluvium", "flow"])
        sort_fields = [c for c in sort_fields if c in data.columns]
        data = data.sort_values(sort_fields, kind="stable").reset_index(drop=True)

        # Cumulate y per (link, flow, yneg).
        data["ycum"] = np.nan
        for ll in data["link"].unique():
            for ss in pd.Series(data["flow"]).cat.categories:
                for yn in (False, True):
                    mask = (
                        (data["link"] == ll)
                        & (data["flow"] == ss)
                        & (data["yneg"] == yn)
                    )
                    if mask.any():
                        data.loc[mask, "ycum"] = cumulate(
                            data.loc[mask, "y"].to_numpy()
                        )

        # Cleanup helper columns.
        # R/stat-flow.r:315-318 drops only ``fissure``, ``adj_deposit``,
        # ``adj_fissure``, ``link`` -- ``adj_order`` is preserved in the
        # output (kept downstream by `geom_flow`).
        for col in ("fissure", "adj_deposit", "adj_fissure", "link"):
            if col in data.columns:
                data = data.drop(columns=[col])
        data["ymin"] = data["ycum"] - data["y"].abs() / 2
        data["ymax"] = data["ycum"] + data["y"].abs() / 2
        data["y"] = data["ycum"]
        data = data.drop(columns=["yneg", "ycum"])

        if min_y is not None:
            data = data[data["ymax"] - data["ymin"] >= min_y]
        if max_y is not None:
            data = data[data["ymax"] - data["ymin"] <= max_y]

        # z-order aesthetic stability.
        data = z_order_aes(data, diff_aes)
        return data.reset_index(drop=True)


def stat_flow(
    mapping: Optional[Mapping] = None,
    data: Any = None,
    *,
    geom: Any = "flow",
    position: Any = "identity",
    decreasing: Any = None,
    reverse: Any = None,
    absolute: Any = None,
    discern: bool = False,
    negate_strata: Any = None,
    aes_bind: Any = None,
    infer_label: bool = False,
    min_y: Optional[float] = None,
    max_y: Optional[float] = None,
    na_rm: bool = False,
    show_legend: Optional[bool] = None,
    inherit_aes: bool = True,
    **kwargs: Any,
) -> Any:
    """Flow-position layer constructor (R: ``stat_flow``).

    Parameters
    ----------
    mapping, data, geom, position, na_rm, show_legend, inherit_aes
        Standard ggplot2_py layer arguments.
    decreasing, reverse, absolute, discern, negate_strata
        Stratum-ordering controls; see :func:`stat_stratum`.
    aes_bind : {None, "none", "flows"}
        Aesthetic-binding strength when ordering lodes within strata.
    infer_label : bool
        Deprecated; use ``aes(label = after_stat(lode))``.
    min_y, max_y : float | None
        Height-based filters on rendered flows.
    """
    params: Dict[str, Any] = {
        "decreasing": decreasing,
        "reverse": reverse,
        "absolute": absolute,
        "discern": discern,
        "negate_strata": negate_strata,
        "aes_bind": aes_bind,
        "infer_label": infer_label,
        "min_y": min_y,
        "max_y": max_y,
        "na_rm": na_rm,
    }
    params.update(kwargs)
    return _layer(
        stat=StatFlow,
        data=data,
        mapping=mapping,
        geom=geom,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )
