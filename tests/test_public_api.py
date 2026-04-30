"""Tests for the public ``ggalluvial.__all__`` surface."""

from __future__ import annotations

import ggalluvial


# All 36 R exports plus 4 Python additions (load_majors, load_vaccinations,
# majors, vaccinations) plus 2 release-metadata dunders (``__version__``,
# ``__r_commit__``) = 42 names total.
_EXPECTED_PUBLIC = {
    # release metadata
    "__version__",
    "__r_commit__",
    # ggproto-equivalent classes
    "GeomAlluvium",
    "GeomFlow",
    "GeomLode",
    "GeomStratum",
    "StatAlluvium",
    "StatFlow",
    "StatStratum",
    # layer factories
    "geom_alluvium",
    "geom_flow",
    "geom_lode",
    "geom_stratum",
    "stat_alluvium",
    "stat_flow",
    "stat_stratum",
    # lode guidance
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
    # data shape (active)
    "is_alluvia_form",
    "is_lodes_form",
    "to_alluvia_form",
    "to_lodes_form",
    # deprecated aliases
    "is_alluvial",
    "is_alluvial_alluvia",
    "is_alluvial_lodes",
    "to_alluvia",
    "to_lodes",
    # other helpers
    "data_to_alluvium",
    "positions_to_flow",
    "self_adjoin",
    # loaders + lazy attrs
    "load_majors",
    "load_vaccinations",
    "majors",
    "vaccinations",
}


def test_all_matches_design_spec() -> None:
    assert set(ggalluvial.__all__) == _EXPECTED_PUBLIC
    # 42 unique names: 36 R exports + 4 Python additions + 2 release-metadata
    # dunders.
    assert len(_EXPECTED_PUBLIC) == 42


def test_all_names_are_callable_or_dataframe() -> None:
    """Every name in __all__ is reachable and non-None."""
    for name in ggalluvial.__all__:
        attr = getattr(ggalluvial, name)
        assert attr is not None, name


def test_version_string() -> None:
    assert ggalluvial.__version__ == "0.12.6"
