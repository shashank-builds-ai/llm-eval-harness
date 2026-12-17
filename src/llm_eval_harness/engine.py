"""Running a dataset against a model."""

from __future__ import annotations

from datetime import datetime, timezone

from .models import Model
from .scorers import score
from .types import CaseResult, EvalCase, RunResult


def run_cases(
    cases: list[EvalCase],
    model: Model,
    *,
    run_name: str = "run",
    created_at: str | None = None,
) -> RunResult:
    """Run every case; a case passes only if all of its scorers pass.

    A case with no scorers is recorded as failed with an explanatory scorer
    result — silently passing unjudged cases would inflate the pass rate.
    Model exceptions are captured per case so one bad prompt cannot abort a
    whole run; the failure shows up in the report instead.
    """
    results: list[CaseResult] = []
    for case in cases:
        try:
            response = model.generate(case.prompt)
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed silently
            from .types import ScorerResult

            results.append(
                CaseResult(
                    case_id=case.id,
                    prompt=case.prompt,
                    response_text="",
                    passed=False,
                    scorer_results=(ScorerResult("model_error", False, f"{type(exc).__name__}: {exc}"),),
                    latency_ms=0.0,
                    cost_usd=0.0,
                    tags=case.tags,
                )
            )
            continue
        if case.scorers:
            scorer_results = tuple(score(spec, response, case) for spec in case.scorers)
        else:
            from .types import ScorerResult

            scorer_results = (ScorerResult("no_scorers", False, "case defines no scorers"),)
        results.append(
            CaseResult(
                case_id=case.id,
                prompt=case.prompt,
                response_text=response.text,
                passed=all(r.passed for r in scorer_results),
                scorer_results=scorer_results,
                latency_ms=response.latency_ms,
                cost_usd=response.cost_usd,
                tags=case.tags,
            )
        )
    return RunResult(
        run_name=run_name,
        model=getattr(model, "name", "unknown"),
        created_at=created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cases=tuple(results),
    )
