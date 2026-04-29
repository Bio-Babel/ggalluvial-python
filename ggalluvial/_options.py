"""Package-level option storage (R source: R/ggalluvial-package.r — ``op.ggalluvial``)."""

from __future__ import annotations

from typing import Any

__all__ = ["get_option", "set_option", "reset_options", "OPTIONS"]


_DEFAULT_OPTIONS: dict[str, Any] = {
    # stratum and lode ordering
    "decreasing": None,           # NA in R
    "reverse": True,
    "absolute": True,
    "cement_alluvia": False,
    "lode_guidance": "zigzag",
    "aes_bind": "none",
    # curves
    "curve_type": "xspline",
    "curve_range": None,          # NA_real_ in R
    "segments": 48,
}

OPTIONS: dict[str, Any] = dict(_DEFAULT_OPTIONS)


def get_option(name: str, default: Any = None) -> Any:
    """Read a ggalluvial-namespaced option.

    Parameters
    ----------
    name : str
        Option name without the ``ggalluvial.`` prefix
        (e.g. ``"decreasing"``, ``"curve_type"``).
    default : Any
        Returned when the option has no entry in the registry.

    Returns
    -------
    Any
        Option value, defaulting to the package default.
    """
    if name in OPTIONS:
        return OPTIONS[name]
    return default


def set_option(name: str, value: Any) -> None:
    """Set a ggalluvial-namespaced option.

    Parameters
    ----------
    name : str
        Option name without the ``ggalluvial.`` prefix.
    value : Any
        New value (any type — R parity stores values as-is).
    """
    OPTIONS[name] = value


def reset_options() -> None:
    """Reset all options to their package defaults."""
    OPTIONS.clear()
    OPTIONS.update(_DEFAULT_OPTIONS)
