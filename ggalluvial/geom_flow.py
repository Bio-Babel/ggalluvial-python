"""GeomFlow + ``geom_flow()`` + ``positions_to_flow`` (R source: R/geom-flow.r)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import grid_py as grid
import numpy as np
import pandas as pd

from ggplot2_py.aes import Mapping, aes
from ggplot2_py.draw_key import draw_key_polygon
from ggplot2_py.geom import PT, Geom
from ggplot2_py.layer import layer as _layer

from ._options import get_option
from ._utils import COLOR_DIFF_AESTHETICS, null_default
from .geom_utils import make_curve_fun
from .self_adjoin import self_adjoin

__all__ = ["GeomFlow", "geom_flow", "positions_to_flow"]


_OUTLINE_TYPES = ("both", "upper", "lower", "full")
_AES_FLOW_TYPES = ("forward", "backward")


def positions_to_flow(
    x0: float,
    x1: float,
    ymin0: float,
    ymax0: float,
    ymin1: float,
    ymax1: float,
    kp0: float,
    kp1: float,
    *,
    knot_prop: bool,
    curve_type: str,
    curve_range: Optional[float],
    segments: Optional[int],
) -> pd.DataFrame:
    """Coordinate generator for a single flow ribbon.

    R: ``positions_to_flow`` (geom-flow.r:209).

    Parameters
    ----------
    x0, x1, ymin0, ymax0, ymin1, ymax1, kp0, kp1 : float
        Corner / knot positions for the flow.
    knot_prop : bool
        If True, ``kp0``/``kp1`` are interpreted as proportions of the
        flow length (``x1 - x0``).
    curve_type : str
        One of ``"spline"``/``"xspline"``, ``"linear"``, ``"cubic"``,
        ``"quintic"``, ``"sine"``, ``"arctangent"``, ``"sigmoid"``.
    curve_range : float | None
        Asymptote bound for ``"arctangent"`` / ``"sigmoid"``.
    segments : int | None
        Number of segments for the parametric curves; falls back to 48,
        clamped to ≥ 3.

    Returns
    -------
    pandas.DataFrame
        Columns ``x``, ``y``, ``shape``, ``bound``.  ``bound`` is 0 for the
        lower edge and 1 for the upper edge; the path is closed by
        repeating the lower edge in reverse.
    """
    if curve_type in ("spline", "xspline"):
        # x-spline path
        k_fore = np.array([0.0, kp0, -kp1, 0.0])
        if knot_prop:
            k_fore = k_fore * (x1 - x0)
        x_fore = np.repeat([x0, x1], 2) + k_fore
        return pd.DataFrame(
            {
                "x": np.concatenate([x_fore, x_fore[::-1]]),
                "y": [ymin0, ymin0, ymin1, ymin1, ymax1, ymax1, ymax0, ymax0],
                "shape": np.tile([0, 1, 1, 0], 2),
                "bound": np.repeat([0, 1], len(x_fore)),
            }
        )
    # Parametric curve path.
    if segments is None:
        segments = 48
    if segments < 3:
        segments = 3
    curve_fn = make_curve_fun(curve_type, curve_range)
    i_fore = np.linspace(0.0, 1.0, segments + 1)
    f_fore = curve_fn(i_fore)
    x_fore = x0 + (x1 - x0) * i_fore
    return pd.DataFrame(
        {
            "x": np.concatenate([x_fore, x_fore[::-1]]),
            "y": np.concatenate(
                [
                    ymin0 + (ymin1 - ymin0) * f_fore,
                    ymax1 + (ymax0 - ymax1) * f_fore,
                ]
            ),
            "shape": 0,
            "bound": np.repeat([0, 1], len(x_fore)),
        }
    )


class GeomFlow(Geom):
    """X-spline / parametric ribbon between adjacent strata (R: ``GeomFlow``)."""

    required_aes: tuple[str, ...] = ("x", "y", "ymin", "ymax")

    default_aes: Mapping = aes(
        linewidth=0.5,
        linetype=1,
        colour="transparent",
        fill="gray",
        alpha=0.5,
    )

    extra_params: tuple[str, ...] = (
        "na_rm",
        "width",
        "knot_pos",
        "knot_prop",
        "curve_type",
        "curve_range",
        "segments",
        "outline_type",
        "aes_flow",
    )

    draw_key = draw_key_polygon
    non_missing_aes: tuple[str, ...] = ("size",)
    rename_size: bool = True

    @staticmethod
    def setup_data(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Add ``xmin``/``xmax``/``knot_pos`` columns.

        R: ``GeomFlow$setup_data`` (geom-flow.r:82).
        """
        width = params.get("width")
        if width is None:
            width = 1.0 / 3.0
        knot_pos = params.get("knot_pos")
        if knot_pos is None:
            knot_pos = 1.0 / 4.0
        out = data.copy()
        out["xmin"] = out["x"] - width / 2.0
        out["xmax"] = out["x"] + width / 2.0
        out["knot_pos"] = knot_pos
        return out

    @staticmethod
    def draw_panel(
        data: pd.DataFrame,
        panel_params: Any,
        coord: Any,
        width: float = 1.0 / 3.0,
        aes_flow: str = "forward",
        knot_pos: float = 1.0 / 4.0,
        knot_prop: bool = True,
        curve_type: Optional[str] = None,
        curve_range: Optional[float] = None,
        segments: Optional[int] = None,
        outline_type: str = "both",
        **_: Any,
    ) -> Any:
        """Build x-spline / parametric flow grobs (R: ``GeomFlow$draw_panel``)."""
        if curve_type is None:
            curve_type = get_option("curve_type")
        if curve_range is None:
            curve_range = get_option("curve_range")
        if segments is None:
            segments = get_option("segments")

        if outline_type not in _OUTLINE_TYPES:
            raise ValueError(
                f"`outline_type` must be one of {_OUTLINE_TYPES}; got {outline_type!r}"
            )
        if aes_flow not in _AES_FLOW_TYPES:
            raise ValueError(
                f"`aes_flow` must be one of {_AES_FLOW_TYPES}; got {aes_flow!r}"
            )

        # Drop one-sided flows.
        data = data.dropna().reset_index(drop=True)

        flow_pos = [
            c
            for c in (
                "x",
                "xmin",
                "xmax",
                "width",
                "knot_pos",
                "y",
                "ymin",
                "ymax",
            )
            if c in data.columns
        ]
        flow_aes = [
            c
            for c in ("linewidth", "size", "linetype", "colour", "fill", "alpha")
            if c in data.columns
        ]
        flow_fore = list(flow_aes) if aes_flow != "backward" else None
        flow_back = list(flow_aes) if aes_flow != "forward" else None

        data = self_adjoin(
            data,
            key="x",
            by=["alluvium"],
            link=flow_pos,
            keep_x=flow_fore,
            keep_y=flow_back,
            suffix=(".0", ".1"),
        )

        aesthetics = [a for a in COLOR_DIFF_AESTHETICS if a in data.columns]
        # R/geom-flow.r:131-134:
        #   data <- data[do.call(order, lapply(
        #     data[, c('step', aesthetics)],
        #     function(x) factor(x, levels = unique(x))
        #   )), ]
        # i.e. order by FIRST-OCCURRENCE factor levels per column, not by
        # raw value.  pandas ``sort_values`` defaults to value sort, which
        # gives a different draw order whenever an aesthetic's natural
        # order does not match alphabetical order (e.g. fill='red'
        # appearing before fill='blue').  Build an integer key via
        # ``pd.factorize`` (which numbers in first-occurrence order) and
        # sort on those.
        sort_cols = ["step"] + list(aesthetics)
        sort_keys = pd.DataFrame(
            {c: pd.factorize(data[c], sort=False)[0] for c in sort_cols},
            index=data.index,
        )
        sort_order = sort_keys.sort_values(by=sort_cols, kind="stable").index
        data = data.loc[sort_order]

        grobs: list[Any] = []
        for _, row in data.iterrows():
            f_path = positions_to_flow(
                float(row["xmax.0"]),
                float(row["xmin.1"]),
                float(row["ymin.0"]),
                float(row["ymax.0"]),
                float(row["ymin.1"]),
                float(row["ymax.1"]),
                float(row["knot_pos.0"]),
                float(row["knot_pos.1"]),
                knot_prop=knot_prop,
                curve_type=curve_type,
                curve_range=curve_range,
                segments=segments,
            )
            row_aes = {a: row[a] for a in flow_aes if a in row.index}
            n_path = len(f_path)
            row_aes_df = pd.DataFrame({k: [v] * n_path for k, v in row_aes.items()})
            f_data = pd.concat([f_path.reset_index(drop=True), row_aes_df], axis=1)

            # R: ``f_coords <- coord$transform(...)`` (geom-flow.r:144); R
            # never checks attribute existence on coord.  ``coord is None``
            # only happens in unit-test probes.
            if coord is None:
                f_coords = f_data
            else:
                f_coords = coord.transform(f_data, panel_params)

            is_full = outline_type == "full"
            lw_or_sz = null_default(f_coords.get("linewidth"), f_coords.get("size"))
            polygon_lwd = (
                float(lw_or_sz.iloc[0]) * PT if is_full and lw_or_sz is not None else 0.0
            )
            polygon_grob = grid.xspline_grob(
                x=f_coords["x"].to_numpy(),
                y=f_coords["y"].to_numpy(),
                shape=f_coords["shape"].to_numpy(),
                open_=False,
                gp=grid.Gpar(
                    fill=f_coords["fill"].iloc[0] if "fill" in f_coords else None,
                    alpha=f_coords["alpha"].iloc[0] if "alpha" in f_coords else None,
                    col=f_coords["colour"].iloc[0] if (is_full and "colour" in f_coords) else None,
                    lty=f_coords["linetype"].iloc[0] if (is_full and "linetype" in f_coords) else 1,
                    lwd=polygon_lwd,
                ),
            )
            if is_full:
                grobs.append(polygon_grob)
                continue

            # Lower / upper bounds.
            if outline_type == "lower":
                f_coords = f_coords[f_coords["bound"] == 0]
            elif outline_type == "upper":
                f_coords = f_coords[f_coords["bound"] == 1]

            line_lwd = (
                float(lw_or_sz.iloc[0]) * PT if lw_or_sz is not None else 0.0
            )
            line_gp = grid.Gpar(
                col=f_coords["colour"].iloc[0] if "colour" in f_coords else None,
                lty=f_coords["linetype"].iloc[0] if "linetype" in f_coords else 1,
                lwd=line_lwd,
            )
            # R/geom-flow.r:180-189 passes ``id = f_coords$bound`` so the
            # upper/lower edges render as separate splines.  ``grid_py``
            # has no ``id`` arg; emit one open xspline per bound and
            # combine via grob_tree.
            line_grobs: list[Any] = []
            for _, bound_chunk in f_coords.groupby("bound", sort=True):
                line_grobs.append(
                    grid.xspline_grob(
                        x=bound_chunk["x"].to_numpy(),
                        y=bound_chunk["y"].to_numpy(),
                        shape=bound_chunk["shape"].to_numpy(),
                        open_=True,
                        gp=line_gp,
                    )
                )
            line_grob = grid.grob_tree(*line_grobs)
            grobs.append(grid.grob_tree(polygon_grob, line_grob))

        # R: ``do.call(grid::grobTree, grobs)`` then ``grob$name <-
        # grobName(grob, "geom_flow")``.  An empty ``grobs`` list yields an
        # empty gTree (not a nullGrob), matching R's behaviour.
        out = grid.grob_tree(*grobs)
        out.name = grid.grob_name(out, "geom_flow")
        return out


def geom_flow(
    mapping: Optional[Mapping] = None,
    data: Any = None,
    *,
    stat: Any = "flow",
    position: Any = "identity",
    width: float = 1.0 / 3.0,
    knot_pos: float = 1.0 / 4.0,
    knot_prop: bool = True,
    curve_type: Optional[str] = None,
    curve_range: Optional[float] = None,
    segments: Optional[int] = None,
    outline_type: str = "both",
    aes_flow: str = "forward",
    na_rm: bool = False,
    show_legend: Optional[bool] = None,
    inherit_aes: bool = True,
    **kwargs: Any,
) -> Any:
    """Flow geom layer constructor (R: ``geom_flow``).

    Parameters
    ----------
    mapping, data, stat, position, na_rm, show_legend, inherit_aes
        Standard ggplot2_py layer arguments.
    width : float
        Stratum rectangle width as a proportion of the gap between axes.
    knot_pos : float
        Distance of x-spline knots from each stratum.
    knot_prop : bool
        If True, ``knot_pos`` is a proportion of the flow length.
    curve_type : str | None
        ``"xspline"`` (default) or one of the parametric curves.
    curve_range : float | None
        Symmetric asymptote bound for ``"arctangent"`` / ``"sigmoid"``.
    segments : int | None
        Number of segments per parametric curve (default 48, clamped ≥3).
    outline_type : {"both", "upper", "lower", "full"}
        Outline rendering mode.
    aes_flow : {"forward", "backward"}
        Whether flows take their aesthetic from the source ("forward") or
        the destination ("backward") lode.
    """
    if outline_type not in _OUTLINE_TYPES:
        raise ValueError(
            f"`outline_type` must be one of {_OUTLINE_TYPES}; got {outline_type!r}"
        )
    if aes_flow not in _AES_FLOW_TYPES:
        raise ValueError(
            f"`aes_flow` must be one of {_AES_FLOW_TYPES}; got {aes_flow!r}"
        )
    params: Dict[str, Any] = {
        "width": width,
        "knot_pos": knot_pos,
        "knot_prop": knot_prop,
        "curve_type": curve_type,
        "curve_range": curve_range,
        "segments": segments,
        "outline_type": outline_type,
        "aes_flow": aes_flow,
        "na_rm": na_rm,
    }
    params.update(kwargs)
    return _layer(
        geom=GeomFlow,
        mapping=mapping,
        data=data,
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )
