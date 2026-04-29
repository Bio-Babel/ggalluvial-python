"""GeomAlluvium + ``geom_alluvium()`` + ``data_to_alluvium`` (R source: R/geom-alluvium.r)."""

from __future__ import annotations

import warnings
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

__all__ = ["GeomAlluvium", "geom_alluvium", "data_to_alluvium"]


_OUTLINE_TYPES = ("both", "upper", "lower", "full")


def data_to_alluvium(
    data: pd.DataFrame,
    *,
    knot_prop: bool = True,
    curve_type: str = "spline",
    curve_range: Optional[float] = None,
    segments: Optional[int] = None,
) -> pd.DataFrame:
    """Coordinate generator for one alluvium across all axes.

    R: ``data_to_alluvium`` (geom-alluvium.r:207).

    Parameters
    ----------
    data : pandas.DataFrame
        One row per axis the alluvium passes through; required columns
        include ``x``, ``width``, ``ymin``, ``ymax``, ``knot_pos``.
    knot_prop : bool
        If True, ``knot_pos`` values are interpreted as proportions of
        each flow length.
    curve_type : str
        ``"spline"``/``"xspline"`` (default) or one of the parametric
        curves ``"linear"``, ``"cubic"``, ``"quintic"``, ``"sine"``,
        ``"arctangent"``, ``"sigmoid"``.
    curve_range : float | None
        Symmetric asymptote bound for ``"arctangent"``/``"sigmoid"``.
    segments : int | None
        Segments per flow curve when not using x-spline.

    Returns
    -------
    pandas.DataFrame
        Columns ``x, y, shape, bound``.
    """
    n = len(data)
    if n == 1:
        x = float(data["x"].iloc[0])
        ymin = float(data["ymin"].iloc[0])
        ymax = float(data["ymax"].iloc[0])
        w = float(data["width"].iloc[0])
        return pd.DataFrame(
            {
                "x": [x - w / 2, x + w / 2, x + w / 2, x - w / 2],
                "y": [ymin, ymin, ymax, ymax],
                "shape": [0] * 4,
                "bound": [0, 0, 1, 1],
            }
        )

    if curve_type in ("spline", "xspline"):
        # x-spline coordinates (more than one axis).
        widths = data["width"].to_numpy()
        knot_pos = data["knot_pos"].to_numpy()
        xs = data["x"].to_numpy()
        ymins = data["ymin"].to_numpy()
        ymaxs = data["ymax"].to_numpy()

        # Per R: w_fore <- rep(width, c(3, rep(4, n-2), 3))
        rep_pattern = [3] + [4] * (n - 2) + [3]
        w_fore = np.repeat(widths, rep_pattern)
        k_fore = np.repeat(knot_pos, rep_pattern)
        if knot_prop:
            # Distances between strata.  R/geom-alluvium.r:232-234:
            #   b_fore <- rep(x, c(1, rep(2, n-2), 1)) +
            #             c(1, -1) * rep(width/2, c(1, rep(2, n-2), 1))
            # Sign pattern is ``c(1, -1)`` recycled — right-edge then
            # left-edge per stratum pair.
            b_pattern = [1] + [2] * (n - 2) + [1]
            total = sum(b_pattern)
            sign_recycle = np.tile([1.0, -1.0], (total + 1) // 2)[:total]
            b_fore = (
                np.repeat(xs, b_pattern)
                + sign_recycle * np.repeat(widths / 2.0, b_pattern)
            )
            # R: ``diff(b_fore)[seq(length(b_fore)-1L) %% 2L]``.  R's
            # positional indexing drops zeros, so the result is just
            # ``diff(b_fore)[1]`` repeated n-1 times.  Always reuse the
            # first gap.
            d_fore = np.full(n - 1, np.diff(b_fore)[0])
            scale = np.concatenate(
                [[0.0], np.repeat(d_fore, [4] * (n - 1)), [0.0]]
            )
            k_fore = k_fore * scale
        x_signs = np.concatenate(
            [[-1], np.tile([1, 1, -1, -1], n - 1), [1]]
        )
        k_signs = np.concatenate(
            [[0], np.tile([0, 1, -1, 0], n - 1), [0]]
        )
        x_fore = np.repeat(xs, rep_pattern) + w_fore / 2 * x_signs + k_fore * k_signs
        ymin_fore = np.repeat(ymins, rep_pattern)
        ymax_fore = np.repeat(ymaxs, rep_pattern)
        shape_fore = np.concatenate(
            [[0], np.tile([0, 1, 1, 0], n - 1), [0]]
        )
        return pd.DataFrame(
            {
                "x": np.concatenate([x_fore, x_fore[::-1]]),
                "y": np.concatenate([ymin_fore, ymax_fore[::-1]]),
                "shape": np.tile(shape_fore, 2),
                "bound": np.repeat([0, 1], len(x_fore)),
            }
        )

    # Parametric curve path.  Mirrors R/geom-alluvium.r:213-282 which does
    # NOT default or clamp ``segments`` here — both are the caller's job
    # (``GeomAlluvium$draw_group``).  Passing ``None`` from Python therefore
    # raises a TypeError, matching R's failure when ``segments`` is unset.
    curve_fn = make_curve_fun(curve_type, curve_range)
    i_once = np.linspace(0.0, 1.0, int(segments) + 1)
    f_once = curve_fn(i_once)

    # R/geom-alluvium.r:260 reads ``data$w``.  Because R's ``$`` performs
    # partial column-name matching, this resolves to ``data$w`` when an
    # exact ``w`` column exists and falls back to ``data$width`` (the
    # column written upstream by ``GeomAlluvium$draw_group``) otherwise.
    # Mirror that resolution order here.
    if "w" in data.columns:
        widths = data["w"].to_numpy(dtype=float)
    else:
        widths = data["width"].to_numpy(dtype=float)
    xs = data["x"].to_numpy()
    ymins = data["ymin"].to_numpy()
    ymaxs = data["ymax"].to_numpy()
    b_fore = np.column_stack([xs - widths / 2, xs + widths / 2]).reshape(-1)

    x_fore_parts: list[np.ndarray] = [b_fore[:1]]
    for k in range(n - 1):
        x_fore_parts.append(
            b_fore[2 * k + 1] + (b_fore[2 * k + 2] - b_fore[2 * k + 1]) * i_once
        )
    x_fore_parts.append(b_fore[-1:])
    x_fore = np.concatenate(x_fore_parts)

    ymin_parts: list[np.ndarray] = [ymins[:1]]
    for k in range(n - 1):
        ymin_parts.append(ymins[k] + (ymins[k + 1] - ymins[k]) * f_once)
    ymin_parts.append(ymins[-1:])
    ymin_fore = np.concatenate(ymin_parts)

    ymax_parts: list[np.ndarray] = [ymaxs[:1]]
    for k in range(n - 1):
        ymax_parts.append(ymaxs[k] + (ymaxs[k + 1] - ymaxs[k]) * f_once)
    ymax_parts.append(ymaxs[-1:])
    ymax_fore = np.concatenate(ymax_parts)

    return pd.DataFrame(
        {
            "x": np.concatenate([x_fore, x_fore[::-1]]),
            "y": np.concatenate([ymin_fore, ymax_fore[::-1]]),
            "shape": 0,
            "bound": np.repeat([0, 1], len(x_fore)),
        }
    )


class GeomAlluvium(Geom):
    """X-spline alluvium (whole-row ribbon, R: ``GeomAlluvium``)."""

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
    )

    draw_key = draw_key_polygon
    non_missing_aes: tuple[str, ...] = ("size",)
    rename_size: bool = True

    @staticmethod
    def setup_data(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        """Add ``knot_pos``, validate aesthetic-within-alluvium consistency.

        R: ``GeomAlluvium$setup_data`` (geom-alluvium.r:94).
        """
        if params.get("aes_flow") is not None:
            warnings.warn(
                "Parameter `aes_flow` cannot be used in `geom_alluvium`, "
                "and will be ignored; use `geom_lode` and `geom_flow` instead.",
                stacklevel=2,
            )
            params = {k: v for k, v in params.items() if k != "aes_flow"}

        aesthetics = [a for a in COLOR_DIFF_AESTHETICS if a in data.columns]
        if (
            "alluvium" in data.columns
            and aesthetics
            and data[["alluvium", *aesthetics]].drop_duplicates().shape[0]
            != data["alluvium"].nunique(dropna=False)
        ):
            warnings.warn(
                "Some differentiation aesthetics vary within alluvia, "
                "and will be diffused by their first value.\n"
                "Consider using `geom_flow()` instead.",
                stacklevel=2,
            )

        knot_pos = params.get("knot_pos")
        if knot_pos is None:
            knot_pos = 1.0 / 4.0
        out = data.copy()
        out["knot_pos"] = knot_pos
        return out

    @staticmethod
    def draw_group(
        data: pd.DataFrame,
        panel_scales: Any,
        coord: Any,
        width: float = 1.0 / 3.0,
        knot_pos: float = 1.0 / 4.0,
        knot_prop: bool = True,
        curve_type: Optional[str] = None,
        curve_range: Optional[float] = None,
        segments: Optional[int] = None,
        outline_type: str = "both",
        **_: Any,
    ) -> Any:
        """Build x-spline / parametric alluvium grobs (R: ``GeomAlluvium$draw_group``)."""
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

        data = data.copy()
        data["width"] = width

        first_row_cols = [
            c
            for c in data.columns
            if c not in ("x", "xmin", "xmax", "width", "knot_pos", "y", "ymin", "ymax")
        ]
        first_row = data[first_row_cols].iloc[[0]].reset_index(drop=True)

        # R/geom-alluvium.r:142-145: default to 48 segments per curve, then
        # clamp ``< 3`` up to 3.  Both happen at the caller, not inside
        # ``data_to_alluvium``.
        if segments is None:
            segments = 48
        elif segments < 3:
            segments = 3

        curve_data = data_to_alluvium(
            data,
            knot_prop=knot_prop,
            curve_type=curve_type,
            curve_range=curve_range,
            segments=segments,
        )

        n_path = len(curve_data)
        first_row_repeated = pd.concat([first_row] * n_path, ignore_index=True)
        combined = pd.concat(
            [first_row_repeated, curve_data.reset_index(drop=True)], axis=1
        )

        # R: ``coords <- coord$transform(...)`` (geom-alluvium.r:148).  R has
        # no analogue of ``hasattr``; the coord must implement transform.
        # ``coord is None`` only occurs in unit-test probes, hence the bare
        # passthrough — no silent fallback for malformed coord objects.
        if coord is None:
            coords = combined
        else:
            coords = coord.transform(combined, panel_scales)

        is_full = outline_type == "full"
        lw_or_sz = null_default(coords.get("linewidth"), coords.get("size"))
        polygon_lwd = (
            float(lw_or_sz.iloc[0]) * PT
            if is_full and lw_or_sz is not None
            else 0.0
        )
        polygon_grob = grid.xspline_grob(
            x=coords["x"].to_numpy(),
            y=coords["y"].to_numpy(),
            shape=coords["shape"].to_numpy(),
            open_=False,
            gp=grid.Gpar(
                fill=coords["fill"].iloc[0] if "fill" in coords else None,
                alpha=coords["alpha"].iloc[0] if "alpha" in coords else None,
                col=coords["colour"].iloc[0] if (is_full and "colour" in coords) else None,
                lty=coords["linetype"].iloc[0] if (is_full and "linetype" in coords) else 1,
                lwd=polygon_lwd,
            ),
        )

        if is_full:
            polygon_grob.name = grid.grob_name(polygon_grob, "geom_alluvium")
            return polygon_grob

        if outline_type == "lower":
            coords = coords[coords["bound"] == 0]
        elif outline_type == "upper":
            coords = coords[coords["bound"] == 1]
        line_lwd = (
            float(lw_or_sz.iloc[0]) * PT if lw_or_sz is not None else 0.0
        )
        line_gp = grid.Gpar(
            col=coords["colour"].iloc[0] if "colour" in coords else None,
            lty=coords["linetype"].iloc[0] if "linetype" in coords else 1,
            lwd=line_lwd,
        )
        # R/geom-alluvium.r:183-192 passes ``id = coords$bound`` so the
        # lower (bound==0) and upper (bound==1) edges render as two
        # separate splines.  ``grid_py.xspline_grob`` has no ``id`` arg,
        # so emit one grob per distinct bound and combine via grob_tree
        # — semantically identical to the R behaviour.
        line_grobs: list[Any] = []
        for bound_value, bound_chunk in coords.groupby("bound", sort=True):
            line_grobs.append(
                grid.xspline_grob(
                    x=bound_chunk["x"].to_numpy(),
                    y=bound_chunk["y"].to_numpy(),
                    shape=bound_chunk["shape"].to_numpy(),
                    open_=True,
                    gp=line_gp,
                )
            )
        line_grob = grid.grob_tree(*line_grobs) if line_grobs else grid.null_grob()
        out = grid.grob_tree(polygon_grob, line_grob)
        out.name = grid.grob_name(out, "geom_alluvium")
        return out


def geom_alluvium(
    mapping: Optional[Mapping] = None,
    data: Any = None,
    *,
    stat: Any = "alluvium",
    position: Any = "identity",
    width: float = 1.0 / 3.0,
    knot_pos: float = 1.0 / 4.0,
    knot_prop: bool = True,
    curve_type: Optional[str] = None,
    curve_range: Optional[float] = None,
    segments: Optional[int] = None,
    outline_type: str = "both",
    na_rm: bool = False,
    show_legend: Optional[bool] = None,
    inherit_aes: bool = True,
    **kwargs: Any,
) -> Any:
    """Alluvium geom layer constructor (R: ``geom_alluvium``).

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
        Symmetric asymptote bound for ``"arctangent"``/``"sigmoid"``.
    segments : int | None
        Number of segments per parametric curve (default 48, clamped ≥3).
    outline_type : {"both", "upper", "lower", "full"}
        Outline rendering mode.
    """
    if outline_type not in _OUTLINE_TYPES:
        raise ValueError(
            f"`outline_type` must be one of {_OUTLINE_TYPES}; got {outline_type!r}"
        )
    params: Dict[str, Any] = {
        "width": width,
        "knot_pos": knot_pos,
        "knot_prop": knot_prop,
        "curve_type": curve_type,
        "curve_range": curve_range,
        "segments": segments,
        "outline_type": outline_type,
        "na_rm": na_rm,
    }
    params.update(kwargs)
    return _layer(
        geom=GeomAlluvium,
        mapping=mapping,
        data=data,
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )
