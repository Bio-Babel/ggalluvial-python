"""End-to-end port of tutorials/ggalluvial.ipynb (the primary vignette).

Builds a tiny synthetic dataset in alluvia (wide) form, verifies its
shape, reshapes it to lodes (long) form, and composes a basic alluvial
plot plus a wide-form multi-axis variant using axis1/axis2 aesthetics.
No network access, no GUI, no large datasets — the plot objects are
composed but never rendered/displayed.
"""

from __future__ import annotations

import pandas as pd

import ggalluvial as gga
from ggplot2_py import (
    aes,
    ggplot,
    ggtitle,
    scale_x_discrete,
    geom_text,
)


def build_basic_alluvial_plot() -> object:
    """Reshape wide data to lodes form and compose a labelled alluvial plot."""
    wide = pd.DataFrame(
        {
            "Class": ["1st", "2nd", "3rd", "Crew"],
            "Sex": ["Male", "Female", "Male", "Female"],
            "Survived": ["No", "Yes", "No", "Yes"],
            "Freq": [118, 4, 387, 20],
        }
    )
    assert gga.is_alluvia_form(wide, axes=["Class", "Sex"], silent=True)

    long = gga.to_lodes_form(wide, axes=["Class", "Sex"], key="Demographic")
    assert gga.is_lodes_form(long, key="Demographic", value="stratum", id="alluvium")

    plot = (
        ggplot(
            long,
            aes(
                x="Demographic",
                stratum="stratum",
                alluvium="alluvium",
                y="Freq",
                label="stratum",
            ),
        )
        + scale_x_discrete(expand=(0.05, 0.05))
        + gga.geom_alluvium(aes(fill="Survived"))
        + gga.geom_stratum()
        + geom_text(stat="stratum")
        + ggtitle("Basic alluvial plot (synthetic data)")
    )
    return plot


def build_wide_form_multi_axis_plot() -> object:
    """Plot wide-form data directly via axis1/axis2 without an explicit reshape."""
    wide = pd.DataFrame(
        {
            "Admit": ["Admitted", "Rejected", "Admitted", "Rejected"],
            "Gender": ["Male", "Male", "Female", "Female"],
            "Freq": [512, 313, 89, 19],
        }
    )
    plot = (
        ggplot(wide, aes(y="Freq", axis1="Admit", axis2="Gender"))
        + gga.geom_alluvium(aes(fill="Admit"), width=1 / 8)
        + gga.geom_stratum(width=1 / 8)
        + ggtitle("Wide-form multi-axis plot (synthetic data)")
    )
    return plot


def main() -> None:
    basic = build_basic_alluvial_plot()
    wide_form = build_wide_form_multi_axis_plot()
    print("Composed", type(basic).__name__, "and", type(wide_form).__name__)


if __name__ == "__main__":
    main()
