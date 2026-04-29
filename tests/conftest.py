"""Shared pytest fixtures for ggalluvial-python."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="session")
def titanic_alluvia() -> pd.DataFrame:
    """Titanic dataset in alluvia (wide) form, R reference.

    Built once via ``as.data.frame(Titanic)`` and saved to parquet alongside
    this conftest so the tests don't need an R round-trip.
    """
    return pd.read_parquet(Path(__file__).with_name("_titanic_alluvia.parquet"))


@pytest.fixture(scope="session")
def titanic_lodes() -> pd.DataFrame:
    """Titanic dataset in lodes (long) form, R reference (test-alluvial-data.r:36)."""
    return pd.read_parquet(Path(__file__).with_name("_titanic_lodes.parquet"))
