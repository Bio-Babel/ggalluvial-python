"""ggalluvial — Alluvial plots for ggplot2-python.

Python port of the R package ``ggalluvial`` (v0.12.6), extending
``ggplot2_py`` with the alluvial-diagram grammar of graphics.

The public API mirrors R 1:1: 36 R exports map to 36 Python names plus
two dataset loaders and two lazy module-level dataframes (40 total).
"""

from __future__ import annotations

from typing import Any

from ._devel import (
    is_alluvial,
    is_alluvial_alluvia,
    is_alluvial_lodes,
    to_alluvia,
    to_lodes,
)
from .alluvial_data import (
    is_alluvia_form,
    is_lodes_form,
    to_alluvia_form,
    to_lodes_form,
)
from .datasets import load_majors, load_vaccinations
from .geom_alluvium import GeomAlluvium, data_to_alluvium, geom_alluvium
from .geom_flow import GeomFlow, geom_flow, positions_to_flow
from .geom_lode import GeomLode, geom_lode
from .geom_stratum import GeomStratum, geom_stratum
from .lode_guidance import (
    lode_backfront,
    lode_backward,
    lode_forward,
    lode_frontback,
    lode_leftright,
    lode_leftward,
    lode_rightleft,
    lode_rightward,
    lode_zagzig,
    lode_zigzag,
)
from .self_adjoin import self_adjoin
from .stat_alluvium import StatAlluvium, stat_alluvium
from .stat_flow import StatFlow, stat_flow
from .stat_stratum import StatStratum, stat_stratum

__version__ = "0.12.6"
__r_commit__ = "285f734"

__all__ = [
    "__version__",
    "__r_commit__",
    # ggproto-equivalent classes (7)
    "GeomAlluvium",
    "GeomFlow",
    "GeomLode",
    "GeomStratum",
    "StatAlluvium",
    "StatFlow",
    "StatStratum",
    # layer factories (7)
    "geom_alluvium",
    "geom_flow",
    "geom_lode",
    "geom_stratum",
    "stat_alluvium",
    "stat_flow",
    "stat_stratum",
    # lode guidance (10)
    "lode_backfront",
    "lode_backward",
    "lode_forward",
    "lode_frontback",
    "lode_leftright",
    "lode_leftward",
    "lode_rightleft",
    "lode_rightward",
    "lode_zagzig",
    "lode_zigzag",
    # data shape (4 active)
    "is_alluvia_form",
    "is_lodes_form",
    "to_alluvia_form",
    "to_lodes_form",
    # deprecated aliases (5)
    "is_alluvial",
    "is_alluvial_alluvia",
    "is_alluvial_lodes",
    "to_alluvia",
    "to_lodes",
    # other helpers (3)
    "data_to_alluvium",
    "positions_to_flow",
    "self_adjoin",
    # data loaders + lazy module attrs (4)
    "load_majors",
    "load_vaccinations",
    "majors",
    "vaccinations",
]


_LAZY_LOADERS: dict[str, Any] = {
    "majors": load_majors,
    "vaccinations": load_vaccinations,
}
_LAZY_CACHE: dict[str, Any] = {}


def __getattr__(name: str) -> Any:
    """Lazily expose ``majors`` / ``vaccinations`` as module-level dataframes.

    PEP-562 hook.  First access pays the ``read_parquet`` cost, then a cached
    copy is returned on subsequent attribute accesses, mirroring R's
    ``data(majors)`` / ``data(vaccinations)`` semantics.
    """
    loader = _LAZY_LOADERS.get(name)
    if loader is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name not in _LAZY_CACHE:
        _LAZY_CACHE[name] = loader()
    return _LAZY_CACHE[name]


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
