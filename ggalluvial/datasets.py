"""Bundled example datasets (R source: R/data.r — ``majors``, ``vaccinations``)."""

from __future__ import annotations

import pandas as pd

from ._data import load_parquet

__all__ = ["load_majors", "load_vaccinations"]


def load_majors() -> pd.DataFrame:
    """Return the ``majors`` dataset as a fresh ``pandas.DataFrame``.

    Returns
    -------
    pandas.DataFrame
        Eighty rows × three columns (``student``, ``semester``, ``curriculum``).
        ``semester`` is a ``pandas.Categorical`` with eight levels in
        ``CURR1, CURR3, CURR5, CURR7, CURR9, CURR11, CURR13, CURR15`` order.
    """
    return load_parquet("majors")


def load_vaccinations() -> pd.DataFrame:
    """Return the ``vaccinations`` dataset as a fresh ``pandas.DataFrame``.

    Returns
    -------
    pandas.DataFrame
        117 rows × six columns (``survey``, ``freq``, ``subject``, ``response``,
        ``start_date``, ``end_date``).  ``survey`` and ``response`` are
        ``pandas.Categorical``; the date columns are ``datetime64[ns]``.
    """
    return load_parquet("vaccinations")
