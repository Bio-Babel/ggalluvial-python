"""GeomStratum + ``geom_stratum()`` (R source: R/geom-stratum.r)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import grid_py as grid
import pandas as pd

from ggplot2_py.aes import Mapping, aes
from ggplot2_py.draw_key import draw_key_polygon
from ggplot2_py.geom import GeomPolygon, GeomRect
from ggplot2_py.layer import layer as _layer

from .geom_utils import rect_to_poly

__all__ = ["GeomStratum", "geom_stratum"]


class GeomStratum(GeomRect):
    """Rectangle geom for strata (R: ``GeomStratum``).

    Subclass of :class:`ggplot2_py.GeomRect`; ``draw_panel`` builds one
    polygon grob per stratum row, mirroring R's lifted GeomRect path.
    """

    required_aes: tuple[str, ...] = ("x", "y", "ymin", "ymax")

    default_aes: Mapping = aes(
        size=0.5,
        linewidth=0.5,
        linetype=1,
        colour="black",
        fill="white",
        alpha=1,
    )

    extra_params: tuple[str, ...] = ("na_rm", "width")

    draw_key = draw_key_polygon

    @staticmethod
    def setup_data(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Add ``xmin`` / ``xmax`` from ``x`` and a per-axis ``width``.

        R: ``GeomStratum$setup_data`` (geom-stratum.r:53).
        """
        width = params.get("width")
        if width is None:
            width = 1.0 / 3.0
        out = data.copy()
        out["xmin"] = out["x"] - width / 2.0
        out["xmax"] = out["x"] + width / 2.0
        return out

    @staticmethod
    def draw_panel(
        data: pd.DataFrame,
        panel_params: Any,
        coord: Any,
        width: float = 1.0 / 3.0,
        **_: Any,
    ) -> Any:
        """Build one polygon grob per stratum row.

        R: ``GeomStratum$draw_panel`` (geom-stratum.r:63), which
        explicitly notes "taken from GeomRect".
        """
        strat_aes = [
            c
            for c in data.columns
            if c not in ("x", "y", "xmin", "xmax", "ymin", "ymax")
        ]

        # R uses a singleton ``ggproto`` instance; reuse one Python instance
        # for the whole panel rather than re-instantiating per row.
        geom_polygon = GeomPolygon()

        polys: list[Any] = []
        for _, row in data.iterrows():
            poly = rect_to_poly(
                float(row["xmin"]),
                float(row["xmax"]),
                float(row["ymin"]),
                float(row["ymax"]),
            )
            row_aes = pd.DataFrame({c: [row[c]] for c in strat_aes})
            row_aes = pd.concat([row_aes] * 5, ignore_index=True)
            stratum_data = pd.concat(
                [poly.reset_index(drop=True), row_aes], axis=1
            )
            stratum_data["group"] = 1
            polys.append(
                geom_polygon.draw_panel(stratum_data, panel_params, coord)
            )

        # R: ``do.call(grid::grobTree, polys)`` returns an empty gTree
        # when ``polys`` is empty (not a null grob).  Match that.
        grob = grid.grob_tree(*polys)
        grob.name = grid.grob_name(grob, "geom_stratum")
        return grob


def geom_stratum(
    mapping: Optional[Mapping] = None,
    data: Any = None,
    *,
    stat: Any = "stratum",
    position: Any = "identity",
    show_legend: Optional[bool] = None,
    inherit_aes: bool = True,
    width: float = 1.0 / 3.0,
    na_rm: bool = False,
    **kwargs: Any,
) -> Any:
    """Stratum geom layer constructor (R: ``geom_stratum``).

    Parameters
    ----------
    mapping, data, stat, position, show_legend, inherit_aes
        Standard ggplot2_py layer arguments.
    width : float
        Stratum rectangle width as a proportion of the gap between axes.
    na_rm : bool
        If True, drop rows with NA values without warning.
    """
    params: Dict[str, Any] = {"width": width, "na_rm": na_rm}
    params.update(kwargs)
    return _layer(
        geom=GeomStratum,
        mapping=mapping,
        data=data,
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )
