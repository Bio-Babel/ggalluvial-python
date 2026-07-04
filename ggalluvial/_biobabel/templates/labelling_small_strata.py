"""End-to-end port of tutorials/labels.ipynb (labelling small strata).

Demonstrates the three labelling strategies from the tutorial, in
increasing order of sophistication, on a tiny synthetic dataset with one
deliberately tiny stratum: the naive geom_text(stat='stratum') label (which
would overflow a small stratum), the min_y fix that omits short-stratum
labels, and the ggrepel_py solution that repels labels outside the strata.
No network access, no GUI, no large datasets — the plot objects are
composed but never rendered/displayed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import ggalluvial as gga
from ggplot2_py import aes, ggplot, ggtitle, geom_text, scale_x_discrete, theme
from ggrepel_py import geom_text_repel


def _synthetic_survey_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "survey": pd.Categorical(
                ["S1", "S1", "S1", "S2", "S2", "S2"],
                categories=["S1", "S2"],
            ),
            "response": pd.Categorical(
                ["Always", "Sometimes", "Never", "Always", "Sometimes", "Never"],
                categories=["Never", "Sometimes", "Always"],
            ),
            "subject": [1, 2, 3, 1, 2, 3],
            # `Never` is deliberately tiny so its label would overflow.
            "freq": [100, 100, 1, 90, 100, 11],
        }
    )


def build_naive_label_plot(df: pd.DataFrame) -> object:
    """Naive labelling: overflows the tiny 'Never' stratum."""
    return (
        ggplot(
            df,
            aes(x="survey", stratum="response", alluvium="subject",
                y="freq", fill="response", label="response"),
        )
        + scale_x_discrete(expand=(0.1, 0))
        + gga.geom_flow(width=1 / 4)
        + gga.geom_stratum(alpha=0.5, width=1 / 4)
        + geom_text(stat="stratum", size=4)
        + theme(legend_position="none")
        + ggtitle("Naive labelling (overflows small strata)")
    )


def build_min_y_plot(df: pd.DataFrame) -> object:
    """Fix 1: suppress labels on strata shorter than min_y."""
    return (
        ggplot(
            df,
            aes(x="survey", stratum="response", alluvium="subject",
                y="freq", fill="response", label="response"),
        )
        + scale_x_discrete(expand=(0.1, 0))
        + gga.geom_flow(width=1 / 4)
        + gga.geom_stratum(alpha=0.5, width=1 / 4)
        + geom_text(stat="stratum", size=4, min_y=5)
        + theme(legend_position="none")
        + ggtitle("min_y=5 (small strata unlabelled)")
    )


def build_repel_plot(df: pd.DataFrame) -> object:
    """Fix 2: repel labels outside every stratum via ggrepel_py."""
    first_survey = df["survey"].cat.categories[0]
    last_survey = df["survey"].cat.categories[-1]
    df = df.copy()
    df["label_first"] = np.where(
        df["survey"] == first_survey, df["response"].astype(str), np.nan
    )
    df["label_last"] = np.where(
        df["survey"] == last_survey, df["response"].astype(str), np.nan
    )
    return (
        ggplot(
            df,
            aes(x="survey", stratum="response", alluvium="subject",
                y="freq", fill="response"),
        )
        + scale_x_discrete(expand=(0.4, 0))
        + gga.geom_flow(width=1 / 4)
        + gga.geom_stratum(alpha=0.5, width=1 / 4)
        + geom_text_repel(
            aes(label="label_first"), stat="stratum", size=4,
            direction="y", nudge_x=-0.5, na_rm=True,
        )
        + geom_text_repel(
            aes(label="label_last"), stat="stratum", size=4,
            direction="y", nudge_x=0.5, na_rm=True,
        )
        + theme(legend_position="none")
        + ggtitle("geom_text_repel labelling")
    )


def main() -> None:
    df = _synthetic_survey_data()
    naive = build_naive_label_plot(df)
    min_y = build_min_y_plot(df)
    repelled = build_repel_plot(df)
    print("Composed 3 labelling strategies:", [type(p).__name__ for p in (naive, min_y, repelled)])


if __name__ == "__main__":
    main()
