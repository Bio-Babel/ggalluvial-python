"""Smoke test for ggalluvial._biobabel.

Exercises one real path through the package on tiny synthetic data: shape
validation, alluvia -> lodes reshaping, the StatStratum transform, and
layer construction (geom_alluvium/geom_stratum). No network access, no
GUI, no large datasets, no persistent writes outside the interpreter.
"""

from __future__ import annotations


def main() -> None:
    import pandas as pd

    import ggalluvial as gga
    from ggplot2_py import aes, ggplot

    wide = pd.DataFrame(
        {
            "Class": ["1st", "2nd", "3rd"],
            "Sex": ["Male", "Female", "Male"],
            "Freq": [10, 20, 30],
        }
    )
    assert gga.is_alluvia_form(wide, axes=["Class", "Sex"], silent=True)

    long = gga.to_lodes_form(wide, axes=["Class", "Sex"], key="axis")
    assert gga.is_lodes_form(long, key="axis", value="stratum", id="alluvium")

    strata = gga.StatStratum.compute_panel(
        long.assign(y=1, PANEL=1), scales=None
    )
    assert {"ymin", "ymax"}.issubset(strata.columns)

    plot = (
        ggplot(long, aes(x="axis", stratum="stratum", alluvium="alluvium", y="Freq"))
        + gga.geom_alluvium()
        + gga.geom_stratum()
    )
    assert plot is not None

    assert list(gga.lode_zigzag(4, 1)) == [1, 2, 3, 4]

    print("ggalluvial smoke test passed")


if __name__ == "__main__":
    main()
