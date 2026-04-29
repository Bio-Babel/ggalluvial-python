"""Tests for ``_options`` (R source: R/ggalluvial-package.r — ``op.ggalluvial``)."""

from __future__ import annotations

import pytest

from ggalluvial._options import OPTIONS, get_option, reset_options, set_option


@pytest.fixture(autouse=True)
def _restore_options():
    snapshot = dict(OPTIONS)
    yield
    OPTIONS.clear()
    OPTIONS.update(snapshot)


def test_defaults_match_r() -> None:
    # R: ggalluvial.decreasing = NA, ggalluvial.reverse = TRUE, ...
    assert get_option("decreasing") is None
    assert get_option("reverse") is True
    assert get_option("absolute") is True
    assert get_option("cement_alluvia") is False
    assert get_option("lode_guidance") == "zigzag"
    assert get_option("aes_bind") == "none"
    assert get_option("curve_type") == "xspline"
    assert get_option("curve_range") is None
    assert get_option("segments") == 48


def test_set_and_get() -> None:
    set_option("curve_type", "linear")
    assert get_option("curve_type") == "linear"


def test_reset() -> None:
    set_option("reverse", False)
    reset_options()
    assert get_option("reverse") is True


def test_unknown_option_default() -> None:
    assert get_option("never_set", default="fallback") == "fallback"
    assert get_option("never_set") is None
