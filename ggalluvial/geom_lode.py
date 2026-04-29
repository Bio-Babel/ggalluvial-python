"""GeomLode + ``geom_lode()`` (R source: R/geom-lode.r)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import grid_py as grid
import pandas as pd

from ggplot2_py.aes import Mapping, aes
from ggplot2_py.draw_key import draw_key_polygon
from ggplot2_py.geom import Geom, GeomPolygon
from ggplot2_py.layer import layer as _layer

from .geom_utils import rect_to_poly

__all__ = ["GeomLode", "geom_lode"]


class GeomLode(Geom):
    """Lode geom (rectangle, R: ``GeomLode``).

    Inherits ``Geom`` and lifts the rectangle-rendering logic from
    ggplot2's ``GeomRect`` (the R source explicitly comments
    "taken from GeomRect").
    """

    required_aes: tuple[str, ...] = ("x", "y", "ymin", "ymax")

    default_aes: Mapping = aes(
        size=0.5,
        linewidth=0.5,
        linetype=1,
        colour="transparent",
        fill="gray",
        alpha=0.5,
    )

    extra_params: tuple[str, ...] = ("na_rm", "width")

    draw_key = draw_key_polygon

    @staticmethod
    def setup_data(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Add ``xmin`` / ``xmax`` based on ``width``.

        R: ``GeomLode$setup_data`` (geom-lode.r:60).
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
        """Build one polygon grob per lode row (R: ``GeomLode$draw_panel``)."""
        lode_aes = [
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
            row_aes = pd.DataFrame({c: [row[c]] for c in lode_aes})
            row_aes = pd.concat([row_aes] * 5, ignore_index=True)
            lode_data = pd.concat(
                [poly.reset_index(drop=True), row_aes], axis=1
            )
            lode_data["group"] = 1
            polys.append(
                geom_polygon.draw_panel(lode_data, panel_params, coord)
            )

        # R: ``do.call(grid::grobTree, polys)`` returns an empty gTree
        # when ``polys`` is empty (not a null grob).  Match that.
        grob = grid.grob_tree(*polys)
        grob.name = grid.grob_name(grob, "geom_lode")
        return grob


def geom_lode(
    mapping: Optional[Mapping] = None,
    data: Any = None,
    *,
    stat: Any = "alluvium",
    position: Any = "identity",
    width: float = 1.0 / 3.0,
    na_rm: bool = False,
    show_legend: Optional[bool] = None,
    inherit_aes: bool = True,
    **kwargs: Any,
) -> Any:
    """Lode geom layer constructor (R: ``geom_lode``).

    Parameters
    ----------
    mapping, data, stat, position, show_legend, inherit_aes
        Standard ggplot2_py layer arguments.
    width : float
        Lode rectangle width as a proportion of the gap between axes.
    na_rm : bool
        If True, drop rows with NA values without warning.
    """
    params: Dict[str, Any] = {"width": width, "na_rm": na_rm}
    params.update(kwargs)
    return _layer(
        geom=GeomLode,
        mapping=mapping,
        data=data,
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )
