"""Internal parquet loader for bundled datasets (R source: data/*.rda)."""

from __future__ import annotations

from importlib import resources

import pandas as pd

__all__ = ["load_parquet"]


_DATE_COLUMNS: dict[str, tuple[str, ...]] = {
    "vaccinations": ("start_date", "end_date"),
    "majors": (),
}


def load_parquet(name: str) -> pd.DataFrame:
    """Read a bundled parquet from ``ggalluvial/resources``.

    Parameters
    ----------
    name : str
        Asset stem without extension (e.g. ``"majors"``).

    Returns
    -------
    pandas.DataFrame
        Fresh DataFrame copy with date-typed columns coerced to
        ``datetime64[ns]`` (matches R's ``Date`` class for the relevant
        columns of ``vaccinations``).
    """
    pkg = resources.files(__package__).joinpath("resources", f"{name}.parquet")
    with resources.as_file(pkg) as path:
        df = pd.read_parquet(path)
    for col in _DATE_COLUMNS.get(name, ()):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df
