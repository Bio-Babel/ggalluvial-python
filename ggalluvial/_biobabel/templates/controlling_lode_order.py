"""End-to-end port of tutorials/order-rectangles.ipynb (order of the rectangles).

Walks through the same toy dataset as the R vignette: inspects the raw
stat transforms directly (StatStratum/StatAlluvium/StatFlow.compute_panel),
compares lode_guidance strategies, demonstrates aes_bind, manual `order`-
aesthetic control, and the negate_strata convenience parameter. No
network access, no GUI, no large datasets.
"""

from __future__ import annotations

import pandas as pd

import ggalluvial as gga
from ggalluvial.stat_alluvium import StatAlluvium
from ggalluvial.stat_stratum import StatStratum
from ggplot2_py import aes, ggplot


def _toy_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject": ["A", "B", "C", "D", "E"] * 2,
            "collection": [1] * 5 + [2] * 5,
            "category": ["Y", "X", "X", "Y", "X", "X", "Y", "Y", "X", "X"],
            "class": ["one", "one", "one", "two", "two"] * 2,
        }
    )


def inspect_stratum_transform(toy: pd.DataFrame) -> pd.DataFrame:
    """Call StatStratum.compute_panel directly to see the raw positions."""
    data = (
        toy[["collection", "category"]]
        .rename(columns={"collection": "x", "category": "stratum"})
        .copy()
    )
    data["y"] = 1
    data["PANEL"] = 1
    return StatStratum.compute_panel(data, scales=None)


def inspect_alluvium_transform(toy: pd.DataFrame) -> pd.DataFrame:
    """Call StatAlluvium.compute_panel directly to see the raw lode positions."""
    data = (
        toy[["subject", "collection", "category"]]
        .rename(columns={"subject": "alluvium", "collection": "x", "category": "stratum"})
        .copy()
    )
    data["y"] = 1
    data["PANEL"] = 1
    return StatAlluvium.compute_panel(data.copy(), scales=None)


def compare_lode_guidance(n_axes: int = 4) -> dict[str, list[int]]:
    """Compare a few lode_guidance permutations for the same (n, i)."""
    results: dict[str, list[int]] = {}
    for name, fn in (
        ("zigzag", gga.lode_zigzag),
        ("backfront", gga.lode_backfront),
        ("backward", gga.lode_backward),
    ):
        results[name] = [fn(n_axes, i).tolist() for i in range(1, n_axes + 1)]
    return results


def build_manual_order_plot(toy: pd.DataFrame) -> object:
    """Use the `order` aesthetic for a fully user-specified lode order."""
    toy = toy.copy()
    toy["lode_ord"] = list(range(1, 6)) * 2
    return (
        ggplot(toy, aes(x="collection", stratum="category", alluvium="subject"))
        + gga.stat_alluvium(aes(fill="class", order="lode_ord"))
        + gga.stat_stratum()
    )


def build_negate_strata_plot(toy: pd.DataFrame) -> object:
    """Flip a chosen stratum below the baseline without a signed y column."""
    return (
        ggplot(toy, aes(x="collection", stratum="category", alluvium="subject"))
        + gga.geom_flow(negate_strata=["Y"])
        + gga.geom_stratum(negate_strata=["Y"])
    )


def main() -> None:
    toy = _toy_data()
    strata = inspect_stratum_transform(toy)
    lodes = inspect_alluvium_transform(toy)
    guidance = compare_lode_guidance()
    manual_order_plot = build_manual_order_plot(toy)
    negate_plot = build_negate_strata_plot(toy)
    print("stratum rows:", len(strata), "| lode rows:", len(lodes))
    print("lode_guidance('zigzag', 4, 1):", guidance["zigzag"][0])
    print("Composed manual-order and negate_strata plots:",
          type(manual_order_plot).__name__, type(negate_plot).__name__)


if __name__ == "__main__":
    main()
