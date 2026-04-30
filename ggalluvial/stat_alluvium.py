"""StatAlluvium + ``stat_alluvium()`` (R source: R/stat-alluvium.r)."""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd

from ggplot2_py.aes import Mapping, aes
from ggplot2_py.layer import layer as _layer, remove_missing
from ggplot2_py.stat import Stat

from ._devel import deprecate_parameter
from ._options import get_option
from ._utils import (
    COLOR_DIFF_AESTHETICS,
    TEXT_AESTHETICS,
    factor_interaction,
    match_arg,
    xtfrm,
)
from .alluvial_data import to_alluvia_form, to_lodes_form
from .lode_guidance import (
    lode_backfront,
    lode_backward,
    lode_forward,
    lode_frontback,
    lode_zigzag,
)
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

__all__ = ["StatAlluvium", "stat_alluvium"]


from .lode_guidance import lode_zagzig as _lode_zagzig

_LODE_GUIDANCE_BY_NAME: Dict[str, Callable[..., np.ndarray]] = {
    "zigzag": lode_zigzag,
    "zagzig": _lode_zagzig,
    "forward": lode_forward,
    "rightward": lode_forward,
    "backward": lode_backward,
    "leftward": lode_backward,
    "frontback": lode_frontback,
    "rightleft": lode_frontback,
    "backfront": lode_backfront,
    "leftright": lode_backfront,
}


def _alluviate(
    data: pd.DataFrame,
    key: str,
    value: str,
    id: str,
) -> pd.DataFrame:
    """R: ``alluviate`` (stat-alluvium.r:464). Spread *value* over *key* by *id*."""
    return to_alluvia_form(
        data[[key, value, id]].copy(), key=key, value=value, id=id
    )


def _guide_lodes(
    data: pd.DataFrame,
    guidance_fun: Callable[..., np.ndarray],
) -> pd.DataFrame:
    """Apply ``guidance_fun`` to derive a per-axis ordering matrix.

    R: ``guide_lodes`` (stat-alluvium.r:434).
    """
    alluv_dep = _alluviate(data, "x", "deposit", "alluvium")
    alluv_x = [c for c in alluv_dep.columns if c != "alluvium"]

    ord_mat = pd.DataFrame(
        np.full((len(alluv_dep), len(alluv_x)), np.nan, dtype=float),
        columns=alluv_x,
    )
    # R: ``dimnames(ord_mat) <- list(alluv_dep$alluvium, alluv_x)``;
    # keep the alluvium values in their native dtype so downstream merges on
    # ``alluvium`` align without an extra round-trip through ``str``.
    ord_mat.index = pd.Index(alluv_dep["alluvium"].to_numpy(), name="alluvium")

    for xx in alluv_x:
        i = alluv_x.index(xx)
        ord_x = guidance_fun(len(alluv_x), i + 1)
        ordered_axes = [alluv_x[k - 1] for k in ord_x[::-1]]
        ord_mat[xx] = factor_interaction(
            [alluv_dep[a] for a in ordered_axes], drop=True
        )
    return ord_mat


class StatAlluvium(Stat):
    """Alluvium-position stat (R: ``StatAlluvium``)."""

    required_aes: tuple[str, ...] = ("x",)
    default_aes: Mapping = aes(weight=1, stratum=None, alluvium=None)

    extra_params: tuple[str, ...] = (
        "na_rm",
        "decreasing",
        "reverse",
        "absolute",
        "discern",
        "negate_strata",
        "aggregate_y",
        "cement_alluvia",
        "lode_guidance",
        "lode_ordering",
        "aes_bind",
        "infer_label",
        "min_y",
        "max_y",
    )

    @staticmethod
    def setup_params(data: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
        """Normalise ``lode_ordering`` to a 2-D array.

        R: ``StatAlluvium$setup_params`` (stat-alluvium.r:95).
        """
        lo = params.get("lode_ordering")
        if lo is not None and isinstance(lo, list):
            none_indices = [i for i, v in enumerate(lo) if v is None]
            lengths = {len(v) for i, v in enumerate(lo) if v is not None}
            if len(lengths) > 1:
                raise ValueError("Lode orderings have different lengths.")
            if lengths:
                fill_len = next(iter(lengths))
                for i in none_indices:
                    lo[i] = [np.nan] * fill_len
            params["lode_ordering"] = np.array(lo).T
        return {k: v for k, v in params.items() if v is not None}

    @staticmethod
    def setup_data(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Convert alluvia → lodes, fill ``y`` defaults, apply NA policy.

        R: ``StatAlluvium$setup_data`` (stat-alluvium.r:115).
        """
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
                name="stat_alluvium",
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
        aggregate_y: Any = None,
        cement_alluvia: Any = None,
        lode_guidance: Any = None,
        lode_ordering: Any = None,
        aes_bind: Any = None,
        infer_label: bool = False,
        min_y: Optional[float] = None,
        max_y: Optional[float] = None,
        **_: Any,
    ) -> pd.DataFrame:
        """Compute alluvium positions panel-wide (R: stat-alluvium.r:172)."""
        if decreasing is None:
            decreasing = get_option("decreasing")
        if reverse is None:
            reverse = get_option("reverse")
        if absolute is None:
            absolute = get_option("absolute")
        if cement_alluvia is None:
            cement_alluvia = get_option("cement_alluvia")
        if lode_guidance is None:
            lode_guidance = get_option("lode_guidance")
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

        if lode_ordering is not None:
            deprecate_parameter(
                "lode_ordering", msg="Use the `order` aesthetic instead."
            )
            if "order" not in data.columns:
                data = data.copy()
                if isinstance(lode_ordering, np.ndarray) and lode_ordering.ndim == 1:
                    lode_ordering = np.broadcast_to(
                        lode_ordering[:, None],
                        (len(lode_ordering), data["x"].nunique()),
                    )
                # R `as.vector(matrix)` flattens column-major; mirror with
                # ``order="F"`` so each axis re-uses the input vector verbatim.
                data["order"] = np.asarray(lode_ordering).flatten(order="F")
            else:
                warnings.warn(
                    "Aesthetic `order` is specified, "
                    "so parameter `lode_ordering` will be ignored.",
                    stacklevel=2,
                )

        diff_aes = [
            a
            for a in (*COLOR_DIFF_AESTHETICS, *TEXT_AESTHETICS)
            if a in data.columns
        ]

        if aes_bind is not None:
            if isinstance(aes_bind, bool):
                rep = "flows" if aes_bind else "none"
                warnings.warn(
                    "Logical values of `aes_bind` are deprecated; "
                    f"replacing {aes_bind} with '{rep}'.",
                    stacklevel=2,
                )
                aes_bind = rep
            aes_bind = match_arg(aes_bind, ("none", "flows", "alluvia"))

        data = data.copy()
        data["yneg"] = data["y"] < 0
        data["lode"] = data["alluvium"]
        distill_fn = distill_fun(distill)

        weight = data.get("weight")
        if "weight" in data.columns:
            data = data.drop(columns=["weight"])
        if weight is None:
            weight_arr = 1
        else:
            weight_arr = weight.to_numpy()
        data["n"] = weight_arr
        data["count"] = data["y"] * weight_arr

        # R/stat-alluvium.r:253-254 gates on ``! is.null(data$order)`` only;
        # an all-NA ``order`` column is still consulted (NA sorts last via
        # stable sort).  Drop the prior ``.notna().any()`` guard for parity.
        if "order" in data.columns:
            order_arr = xtfrm(data["order"])
            sign = data["yneg"].astype(int).to_numpy() * absolute + reverse
            data["order"] = order_arr * np.power(-1.0, sign)

        if aggregate_y is not None:
            deprecate_parameter("aggregate_y", "cement_alluvia")
            cement_alluvia = aggregate_y

        if cement_alluvia:
            only_vars = [
                c for c in (*diff_aes, "group", "PANEL") if c in data.columns
            ]
            bind_vars = [
                c for c in ("yneg", "stratum", *only_vars) if c in data.columns
            ]
            sum_vars = ["y", "n", "count"]

            # R/stat-alluvium.r:270-273 builds the binding interaction with
            #   ``lapply(data[, bind_vars], addNA, ifany = FALSE)``,
            # which promotes NA in any bind_var column to an explicit
            # factor level so NA-stratum / NA-aesthetic rows still receive
            # a valid integer binding code.
            # ``factor_interaction(drop=True)`` returns NaN for any tuple
            # containing NaN, which would then be silently dropped by the
            # downstream ``groupby(dropna=True)`` and the
            # ``data["alluvium"].map(mapping)`` step.  Replace NA with a
            # sentinel level per column before composing the interaction.
            from .stat_utils import _add_na_level

            bind_cols: list[pd.Series] = []
            for c in bind_vars:
                col = data[c]
                # R's ``addNA(x, ifany=FALSE)`` first coerces character
                # vectors to factor (alphabetical levels) then appends NA
                # as a NEW final level.  Mirror that by promoting non-
                # Categorical Series to Categorical with sorted levels,
                # then letting ``_add_na_level`` append the sentinel at
                # the end (so the sort key for NA rows stays largest).
                if not isinstance(col.dtype, pd.CategoricalDtype):
                    levels = sorted(
                        pd.unique(col.dropna()), key=str
                    )
                    col = pd.Series(
                        pd.Categorical(col, categories=levels), index=col.index
                    )
                if col.isna().any():
                    col = _add_na_level(col)
                bind_cols.append(col)
            data["binding"] = factor_interaction(bind_cols, drop=True)

            luv_dat = _alluviate(data, "x", "binding", "alluvium")
            non_id = [c for c in luv_dat.columns if c != "alluvium"]
            luv_dat = luv_dat.sort_values(by=non_id, kind="stable")

            luv_orig = luv_dat["alluvium"].to_numpy()
            # R's `duplicated(interaction(..., drop=TRUE))` treats NA == NA;
            # build keys with a sentinel for NaN so tuple equality matches.
            _NA_SENTINEL = "<NA>"

            def _key(values: pd.Series) -> tuple:
                return tuple(
                    _NA_SENTINEL if pd.isna(v) else v for v in values
                )

            seen: dict[tuple, int] = {}
            luv_agg = np.empty(len(luv_orig), dtype=float)
            for i in range(len(luv_dat)):
                k = _key(luv_dat[non_id].iloc[i])
                if k not in seen:
                    seen[k] = len(seen) + 1
                luv_agg[i] = seen[k]

            mapping = dict(zip(luv_orig, luv_agg))
            data["alluvium"] = data["alluvium"].map(mapping)

            by_vars = ["x", "yneg", "stratum", "alluvium", "binding"]
            # `stats::aggregate(x, by, FUN)` in R drops rows where any
            # `by_vars` is NA (matching `dropna=True` here).
            agg_lode = (
                data.groupby(by_vars, observed=True, sort=False, dropna=True)["lode"]
                .agg(distill_fn)
                .reset_index()
            )
            agg_only = None
            if only_vars:
                agg_only = (
                    data.groupby(by_vars, observed=True, sort=False, dropna=True)[
                        only_vars
                    ]
                    .agg(_only)
                    .reset_index()
                )
            agg_dat = (
                data.groupby(by_vars, observed=True, sort=False, dropna=True)[sum_vars]
                .sum()
                .reset_index()
            )
            agg_dat = agg_dat.merge(agg_lode, on=by_vars, how="left")
            if agg_only is not None:
                agg_dat = agg_dat.merge(agg_only, on=by_vars, how="left")

            non_sum_cols = [c for c in data.columns if c not in sum_vars]
            data = agg_dat.merge(data[non_sum_cols], how="left").drop_duplicates()
            data = data.drop(columns=["binding"])

        # Define 'deposit'.
        data = deposit_data(data, decreasing, reverse, absolute)

        # Resolve lode_guidance to a callable.
        if isinstance(lode_guidance, str):
            if lode_guidance not in _LODE_GUIDANCE_BY_NAME:
                raise ValueError(
                    f"Unknown lode_guidance {lode_guidance!r}; "
                    f"choose from {tuple(_LODE_GUIDANCE_BY_NAME)}"
                )
            lode_guidance = _LODE_GUIDANCE_BY_NAME[lode_guidance]

        lode_ord = _guide_lodes(data, lode_guidance)
        # R/stat-alluvium.r:333 sets ``names(lode_ord) <- sort(unique(data$x))``;
        # on a factor ``x`` that returns the factor levels (category order)
        # — *not* lexicographic order.  ``_guide_lodes`` already produced
        # ``lode_ord`` whose columns came from ``to_alluvia_form`` and
        # therefore respect Categorical / factor-level order; the columns
        # are already correct, so we melt directly without reassigning.
        lode_ord_long = lode_ord.reset_index()
        # The index name was set to ``alluvium`` in ``_guide_lodes``.
        lode_ord_long = lode_ord_long.melt(
            id_vars="alluvium", var_name="x", value_name="rem_deposit"
        )
        # ``melt`` casts column labels to ``object``; cast back to ``data["x"]``'s
        # native dtype so the merge below preserves it (otherwise a numeric
        # ``x`` is promoted to object on output, and a downstream discrete
        # scale re-trains the values as new strings).
        if isinstance(data["x"].dtype, pd.CategoricalDtype):
            lode_ord_long["x"] = pd.Categorical(
                lode_ord_long["x"],
                categories=list(data["x"].cat.categories),
            )
        else:
            lode_ord_long["x"] = lode_ord_long["x"].astype(data["x"].dtype)
        data = data.merge(lode_ord_long, on=["x", "alluvium"], how="left")

        # Identify fissures.
        n_lodes = data[["x", "stratum"]].drop_duplicates().shape[0]
        fissure_aes = [
            a
            for a in diff_aes
            if data[["x", "stratum", a]].drop_duplicates().shape[0] > n_lodes
        ]
        if not fissure_aes:
            data["fissure"] = 1
        else:
            # R: ``as.integer(interaction(data[, rev(fissure_aes)], drop=TRUE))``;
            # an NA-valued aesthetic yields ``NA_integer_`` for that row.
            # ``factor_interaction`` already returns ``NaN`` for NA tuples,
            # so keep float to preserve NA semantics through the sort.
            interaction_codes = factor_interaction(
                [data[a] for a in reversed(fissure_aes)], drop=True
            )
            sign = data["yneg"].astype(int).to_numpy() * absolute + reverse
            data["fissure"] = interaction_codes * np.power(-1.0, sign)

        # `prop` for after_stat.
        x_sums = (
            data.groupby("x", observed=True, sort=False, dropna=False)["count"]
            .agg(lambda c: np.nansum(np.abs(c)))
            .to_dict()
        )
        data["prop"] = data["count"] / data["x"].map(x_sums)

        # Reverse alluvium order.
        data["fan"] = xtfrm(data["alluvium"]) * (
            -1.0 if reverse else 1.0
        )

        # Sort.  R/stat-alluvium.r:380 gates ``order`` purely on column
        # presence; rely on stable sort to place NaNs.
        sort_fields: list[str] = ["x", "deposit"]
        if "order" in data.columns:
            sort_fields.append("order")
        if aes_bind == "alluvia" and "fissure" in data.columns:
            sort_fields.append("fissure")
        sort_fields.append("rem_deposit")
        if aes_bind == "flows" and "fissure" in data.columns:
            sort_fields.append("fissure")
        sort_fields.append("fan")
        sort_fields = [c for c in sort_fields if c in data.columns]
        data = data.sort_values(sort_fields, kind="stable").reset_index(drop=True)

        # Cumulate per (x, yneg).
        data["ycum"] = np.nan
        for xx in data["x"].unique():
            for yn in (False, True):
                mask = (data["x"] == xx) & (data["yneg"] == yn)
                if mask.any():
                    data.loc[mask, "ycum"] = cumulate(
                        data.loc[mask, "y"].to_numpy()
                    )

        # R/stat-alluvium.r:396-399 drops these unconditionally before
        # ymin/ymax are derived; ``order`` is also discarded regardless of
        # its values (R: ``data$order <- NULL``).
        for col in ("rem_deposit", "order", "fissure", "fan"):
            if col in data.columns:
                data = data.drop(columns=[col])
        data["ymin"] = data["ycum"] - data["y"].abs() / 2
        data["ymax"] = data["ycum"] + data["y"].abs() / 2
        data["y"] = data["ycum"]
        data = data.drop(columns=["yneg", "ycum"])

        # Per-alluvium contiguity flag.
        data = data.sort_values(by=["x", "alluvium"], kind="stable").reset_index(
            drop=True
        )
        data["cont"] = data.duplicated("alluvium") & ~data.duplicated(
            ["x", "alluvium"]
        )
        data["axis"] = contiguate(data["x"])

        # `flow = axis - cumsum(cont)` per alluvium.
        # R: ``mutate(group_by(data, alluvium), flow = axis - cumsum(cont))``
        # (stat-alluvium.r:413-414).  We use ``groupby.transform`` so the
        # result is always a Series indexed identically to ``data`` even
        # when a panel contains only one alluvium (groupby.apply may auto-
        # pivot a Series of length-1 group output to a DataFrame).
        cont_cs = data.groupby(
            "alluvium", observed=True, sort=False, dropna=False
        )["cont"].transform(lambda x: x.astype(int).cumsum())
        data["flow"] = data["axis"].to_numpy() - cont_cs.to_numpy()
        data["group"] = factor_interaction(
            [data["alluvium"], data["flow"]], drop=True
        )

        for col in ("cont", "axis", "flow"):
            if col in data.columns:
                data = data.drop(columns=[col])

        if min_y is not None:
            data = data[data["ymax"] - data["ymin"] >= min_y]
        if max_y is not None:
            data = data[data["ymax"] - data["ymin"] <= max_y]

        data = z_order_aes(data, diff_aes)
        return data.reset_index(drop=True)


def stat_alluvium(
    mapping: Optional[Mapping] = None,
    data: Any = None,
    *,
    geom: Any = "alluvium",
    position: Any = "identity",
    decreasing: Any = None,
    reverse: Any = None,
    absolute: Any = None,
    discern: bool = False,
    negate_strata: Any = None,
    aggregate_y: Any = None,
    cement_alluvia: Any = None,
    lode_guidance: Any = None,
    lode_ordering: Any = None,
    aes_bind: Any = None,
    infer_label: bool = False,
    min_y: Optional[float] = None,
    max_y: Optional[float] = None,
    na_rm: bool = False,
    show_legend: Optional[bool] = None,
    inherit_aes: bool = True,
    **kwargs: Any,
) -> Any:
    """Alluvium-position layer constructor (R: ``stat_alluvium``).

    Parameters
    ----------
    mapping, data, geom, position, na_rm, show_legend, inherit_aes
        Standard ggplot2_py layer arguments.
    decreasing, reverse, absolute, discern, negate_strata
        Stratum-ordering controls; see :func:`ggalluvial.stat_stratum`.
    aggregate_y : bool, optional
        Deprecated; use *cement_alluvia*.
    cement_alluvia : bool, optional
        If True, aggregate ``y`` over equivalent alluvia.
    lode_guidance : str | callable, optional
        Function (or its name) selecting the order in which axes
        contribute to lode placement.
    lode_ordering : array-like, optional
        Deprecated; use the ``order`` aesthetic.
    aes_bind : {None, "none", "flows", "alluvia"}
        Aesthetic-binding strength.
    infer_label : bool
        Deprecated; use ``aes(label = after_stat(lode))``.
    min_y, max_y : float | None
        Height-based filters on rendered alluvia.
    """
    params: Dict[str, Any] = {
        "decreasing": decreasing,
        "reverse": reverse,
        "absolute": absolute,
        "discern": discern,
        "negate_strata": negate_strata,
        "aggregate_y": aggregate_y,
        "cement_alluvia": cement_alluvia,
        "lode_guidance": lode_guidance,
        "lode_ordering": lode_ordering,
        "aes_bind": aes_bind,
        "infer_label": infer_label,
        "min_y": min_y,
        "max_y": max_y,
        "na_rm": na_rm,
    }
    params.update(kwargs)
    return _layer(
        stat=StatAlluvium,
        data=data,
        mapping=mapping,
        geom=geom,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )
