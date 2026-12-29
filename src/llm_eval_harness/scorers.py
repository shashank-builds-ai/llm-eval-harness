"""Pluggable scorers.

A scorer spec is a small dict, e.g. ``{"type": "contains", "value": "Paris"}``.
Built-in types: ``exact``, ``contains``, ``regex``, ``json_schema``,
``latency_budget``, ``cost_budget`` and ``callable`` (a named Python function
registered with :func:`register_scorer`).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

from .types import EvalCase, ModelResponse, ScorerResult

# A custom scorer receives (response, case, spec) and returns bool or ScorerResult.
CustomScorer = Callable[[ModelResponse, EvalCase, dict[str, Any]], "bool | ScorerResult"]

_CUSTOM: dict[str, CustomScorer] = {}


def register_scorer(name: str, fn: CustomScorer) -> None:
    """Register a named custom scorer usable as ``{"type": "callable", "name": name}``."""
    if not name or not callable(fn):
        raise ValueError("register_scorer needs a name and a callable")
    _CUSTOM[name] = fn


def _normalize(text: str, *, case_sensitive: bool, collapse_whitespace: bool) -> str:
    if collapse_whitespace:
        text = " ".join(text.split())
    else:
        text = text.strip()
    return text if case_sensitive else text.casefold()


def _exact(spec: dict[str, Any], response: ModelResponse) -> ScorerResult:
    expected = spec.get("value")
    if not isinstance(expected, str):
        raise ValueError("exact scorer requires a string 'value'")
    case_sensitive = bool(spec.get("case_sensitive", False))
    collapse = bool(spec.get("collapse_whitespace", True))
    got = _normalize(response.text, case_sensitive=case_sensitive, collapse_whitespace=collapse)
    want = _normalize(expected, case_sensitive=case_sensitive, collapse_whitespace=collapse)
    passed = got == want
    return ScorerResult("exact", passed, "" if passed else f"expected {expected!r}, got {response.text.strip()!r}")


def _contains(spec: dict[str, Any], response: ModelResponse) -> ScorerResult:
    values = spec.get("values", spec.get("value"))
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
        raise ValueError("contains scorer requires 'value' (string) or 'values' (list of strings)")
    mode = spec.get("mode", "all")
    if mode not in ("all", "any"):
        raise ValueError("contains scorer 'mode' must be 'all' or 'any'")
    case_sensitive = bool(spec.get("case_sensitive", False))
    haystack = response.text if case_sensitive else response.text.casefold()
    needles = values if case_sensitive else [v.casefold() for v in values]
    hits = [n in haystack for n in needles]
    passed = all(hits) if mode == "all" else any(hits)
    missing = [v for v, hit in zip(values, hits) if not hit]
    detail = "" if passed else f"missing substring(s): {missing}"
    return ScorerResult("contains", passed, detail)


def _regex(spec: dict[str, Any], response: ModelResponse) -> ScorerResult:
    pattern = spec.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("regex scorer requires a string 'pattern'")
    flags = 0
    for name in spec.get("flags", []):
        flag = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}.get(str(name).lower())
        if flag is None:
            raise ValueError(f"regex scorer: unknown flag {name!r} (use i, m, s)")
        flags |= flag
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"regex scorer: invalid pattern: {exc}") from exc
    passed = compiled.search(response.text) is not None
    return ScorerResult("regex", passed, "" if passed else f"pattern {pattern!r} not found")


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
    "any": lambda v: True,
}


def _reject_json_constant(name: str) -> Any:
    # Python's json parser accepts NaN/Infinity/-Infinity as an extension,
    # but they are not valid JSON, so a model emitting them has not produced
    # parseable JSON output and must not pass a json_schema check.
    raise ValueError(f"invalid JSON constant {name!r}")


def _json_schema(spec: dict[str, Any], response: ModelResponse) -> ScorerResult:
    """Lightweight JSON check: parseable object, required keys, value types.

    This is intentionally *schema-ish*, not full JSON Schema: ``required``
    lists mandatory keys and ``types`` maps keys to simple type names.
    """
    required = spec.get("required", [])
    types = spec.get("types", {})
    if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
        raise ValueError("json_schema scorer: 'required' must be a list of strings")
    if not isinstance(types, dict):
        raise ValueError("json_schema scorer: 'types' must be an object")
    for key, type_name in types.items():
        if type_name not in _TYPE_CHECKS:
            raise ValueError(f"json_schema scorer: unknown type {type_name!r} for key {key!r}")
    try:
        parsed = json.loads(response.text, parse_constant=_reject_json_constant)
    except ValueError:
        return ScorerResult("json_schema", False, "response is not valid JSON")
    if not isinstance(parsed, dict):
        return ScorerResult("json_schema", False, "response JSON is not an object")
    problems = [f"missing key {k!r}" for k in required if k not in parsed]
    for key, type_name in types.items():
        if key in parsed and not _TYPE_CHECKS[type_name](parsed[key]):
            problems.append(f"key {key!r} is not of type {type_name}")
    return ScorerResult("json_schema", not problems, "; ".join(problems))


def _budget(spec: dict[str, Any], actual: float, kind: str, unit: str) -> ScorerResult:
    limit = spec.get("max")
    if (
        not isinstance(limit, (int, float))
        or isinstance(limit, bool)
        or not math.isfinite(limit)
        or limit < 0
    ):
        raise ValueError(f"{kind} scorer requires a non-negative finite numeric 'max'")
    passed = actual <= float(limit)
    detail = "" if passed else f"{actual:g}{unit} exceeds budget {float(limit):g}{unit}"
    return ScorerResult(kind, passed, detail)


def score(spec: dict[str, Any], response: ModelResponse, case: EvalCase) -> ScorerResult:
    """Evaluate one scorer spec against a model response."""
    if not isinstance(spec, dict):
        raise ValueError("scorer spec must be an object")
    kind = spec.get("type")
    if kind == "exact":
        return _exact(spec, response)
    if kind == "contains":
        return _contains(spec, response)
    if kind == "regex":
        return _regex(spec, response)
    if kind == "json_schema":
        return _json_schema(spec, response)
    if kind == "latency_budget":
        return _budget(spec, response.latency_ms, "latency_budget", "ms")
    if kind == "cost_budget":
        return _budget(spec, response.cost_usd, "cost_budget", " USD")
    if kind == "callable":
        name = spec.get("name")
        fn = _CUSTOM.get(name) if isinstance(name, str) else None
        if fn is None:
            raise ValueError(f"callable scorer {name!r} is not registered")
        outcome = fn(response, case, spec)
        if isinstance(outcome, ScorerResult):
            return outcome
        return ScorerResult(f"callable:{name}", bool(outcome))
    raise ValueError(f"unknown scorer type {kind!r}")
