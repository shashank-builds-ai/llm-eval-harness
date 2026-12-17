"""Loading evaluation datasets from JSONL files."""

from __future__ import annotations

import json
from pathlib import Path

from .types import EvalCase


def parse_jsonl(text: str) -> list[EvalCase]:
    """Parse JSONL text (one case object per line) into EvalCase objects.

    Blank lines and lines starting with ``#`` are skipped. Duplicate case ids
    are rejected because regression comparison keys results by id.
    """
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
        try:
            case = EvalCase.from_dict(data)
        except ValueError as exc:
            raise ValueError(f"line {line_number}: {exc}") from exc
        if case.id in seen:
            raise ValueError(f"line {line_number}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError("dataset contains no cases")
    return cases


def load_jsonl(path: str | Path) -> list[EvalCase]:
    return parse_jsonl(Path(path).read_text(encoding="utf-8"))
