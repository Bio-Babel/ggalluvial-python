"""Deprecation / defunct parameter warnings + deprecated function aliases.

R source: R/devel.r — wraps :func:`is_lodes_form`, :func:`is_alluvia_form`,
:func:`to_lodes_form`, :func:`to_alluvia_form` for backwards compatibility.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

__all__ = [
    "deprecate_parameter",
    "defunct_parameter",
    "is_alluvial",
    "is_alluvial_lodes",
    "is_alluvial_alluvia",
    "to_lodes",
    "to_alluvia",
]


def _build_message(
    old: str,
    new: Optional[str],
    type_: str,
    msg: Optional[str],
    state: str,
) -> str:
    base = f"The {type_} `{old}` is {state}."
    if new is None:
        suffix = "\nPass unparameterized arguments instead."
    elif new is not None and new != "":
        suffix = f"\nPass arguments to `{new}` instead."
    elif msg is not None:
        suffix = f"\n{msg}"
    else:
        suffix = ""
    return base + suffix


def deprecate_parameter(
    old: str,
    new: Optional[str] = "",
    type_: str = "parameter",
    msg: Optional[str] = None,
) -> None:
    """Issue a ``DeprecationWarning`` matching R's ``deprecate_parameter`` text.

    Parameters
    ----------
    old : str
        The deprecated parameter name.
    new : str | None
        The replacement name (``None`` invites the user to pass arguments
        without a parameter name; the empty string falls through to *msg*).
    type_ : str
        Display label (R default: ``"parameter"``).
    msg : str | None
        Free-form continuation appended after the base message.
    """
    text = _build_message(old, new, type_, msg, state="deprecated")
    warnings.warn(text, DeprecationWarning, stacklevel=3)


def defunct_parameter(
    old: str,
    new: Optional[str] = "",
    type_: str = "parameter",
    msg: Optional[str] = None,
) -> None:
    """Issue a ``FutureWarning`` matching R's ``.Defunct`` text.

    Parameters
    ----------
    old : str
        The defunct parameter name.
    new : str | None
        See :func:`deprecate_parameter`.
    type_ : str
        Display label.
    msg : str | None
        Free-form continuation.
    """
    text = _build_message(old, new, type_, msg, state="defunct")
    # R's `.Defunct` raises an error; we issue a FutureWarning so calling
    # code can still execute.  Tests assert the warning is emitted.
    warnings.warn(text, FutureWarning, stacklevel=3)


# --------------------------------------------------------------------------- #
# Deprecated function shims (R: R/devel.r § ggalluvial-deprecated)
# --------------------------------------------------------------------------- #


def is_alluvial(data: Any, *args: Any, silent: bool = False, **kwargs: Any) -> bool:
    """Deprecated dispatch wrapper for :func:`is_lodes_form` /
    :func:`is_alluvia_form` (R: ``is_alluvial``).

    Routes to ``is_lodes_form`` when ``key``, ``value`` or ``id`` is supplied;
    otherwise to ``is_alluvia_form``.

    Parameters
    ----------
    data : pandas.DataFrame
        Input frame.
    *args, **kwargs
        Forwarded to the dispatched function.
    silent : bool
        Suppress informational messages.

    Returns
    -------
    bool
        Same return type as the dispatched function.
    """
    warnings.warn(
        "The function `is_alluvial()` is deprecated; "
        "use `is_lodes_form()` or `is_alluvia_form()`.",
        DeprecationWarning,
        stacklevel=2,
    )
    from .alluvial_data import is_alluvia_form, is_lodes_form

    if {"key", "value", "id"} & kwargs.keys():
        if "axes" in kwargs:
            raise ValueError(
                "Arguments to `key`, `value`, and `id` are mutually "
                "exclusive with an argument to `axes`."
            )
        return is_lodes_form(data, *args, silent=silent, **kwargs)
    return is_alluvia_form(data, *args, silent=silent, **kwargs)


def is_alluvial_lodes(*args: Any, **kwargs: Any) -> bool:
    """Deprecated alias for :func:`is_lodes_form`."""
    warnings.warn(
        "`is_alluvial_lodes` is deprecated; use `is_lodes_form`.",
        DeprecationWarning,
        stacklevel=2,
    )
    from .alluvial_data import is_lodes_form

    return is_lodes_form(*args, **kwargs)


def is_alluvial_alluvia(*args: Any, **kwargs: Any) -> bool:
    """Deprecated alias for :func:`is_alluvia_form`."""
    warnings.warn(
        "`is_alluvial_alluvia` is deprecated; use `is_alluvia_form`.",
        DeprecationWarning,
        stacklevel=2,
    )
    from .alluvial_data import is_alluvia_form

    return is_alluvia_form(*args, **kwargs)


def to_lodes(*args: Any, **kwargs: Any) -> Any:
    """Deprecated alias for :func:`to_lodes_form`."""
    warnings.warn(
        "`to_lodes` is deprecated; use `to_lodes_form`.",
        DeprecationWarning,
        stacklevel=2,
    )
    from .alluvial_data import to_lodes_form

    return to_lodes_form(*args, **kwargs)


def to_alluvia(*args: Any, **kwargs: Any) -> Any:
    """Deprecated alias for :func:`to_alluvia_form`."""
    warnings.warn(
        "`to_alluvia` is deprecated; use `to_alluvia_form`.",
        DeprecationWarning,
        stacklevel=2,
    )
    from .alluvial_data import to_alluvia_form

    return to_alluvia_form(*args, **kwargs)
