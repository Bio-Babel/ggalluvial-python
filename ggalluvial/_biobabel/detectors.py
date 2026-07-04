"""AST detectors backing ggalluvial's anti_patterns/*.yaml entries."""

from __future__ import annotations

import ast

from biobabel.detector_api import DetectorMatch

_ORDERING_LAYER_NAMES = {
    "stat_stratum",
    "stat_flow",
    "stat_alluvium",
    "geom_stratum",
    "geom_flow",
    "geom_alluvium",
    "geom_lode",
}
_ORDERING_PARAMS = {"reverse", "decreasing", "absolute"}


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _literal_value(node: ast.expr) -> object:
    if isinstance(node, ast.Constant):
        return node.value
    return _UNSUPPORTED


_UNSUPPORTED = object()


def mismatched_layer_ordering_params(tree: ast.AST, args: dict) -> list[DetectorMatch]:
    """Flag alluvial layer calls that disagree on a literal reverse/decreasing/absolute value.

    Collects every `reverse=`/`decreasing=`/`absolute=` keyword argument
    passed with a literal (constant) value to a `stat_stratum`/`stat_flow`/
    `stat_alluvium`/`geom_stratum`/`geom_flow`/`geom_alluvium`/`geom_lode`
    call anywhere in the module, grouped by parameter name. Once a
    parameter has two calls with differing literal values, every later
    call whose value differs from the first-seen value for that parameter
    is reported.
    """
    first_value_by_param: dict[str, object] = {}
    matches: list[DetectorMatch] = []

    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    calls.sort(key=lambda n: (n.lineno, n.col_offset))

    for node in calls:
        name = _call_name(node)
        if name not in _ORDERING_LAYER_NAMES:
            continue
        for kw in node.keywords:
            if kw.arg not in _ORDERING_PARAMS:
                continue
            value = _literal_value(kw.value)
            if value is _UNSUPPORTED:
                continue
            if kw.arg not in first_value_by_param:
                first_value_by_param[kw.arg] = value
                continue
            if value != first_value_by_param[kw.arg]:
                matches.append(
                    DetectorMatch(
                        line=node.lineno,
                        detail={
                            "layer": name,
                            "param": kw.arg,
                            "value": repr(value),
                            "expected": repr(first_value_by_param[kw.arg]),
                        },
                    )
                )
    return matches
