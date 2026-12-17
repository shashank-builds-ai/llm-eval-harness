"""Core data types for the evaluation harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    """One test case: a prompt plus the scorer specs that judge the reply."""

    id: str
    prompt: str
    scorers: tuple[dict[str, Any], ...] = ()
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        if not isinstance(data, dict):
            raise ValueError("eval case must be a JSON object")
        case_id = data.get("id")
        prompt = data.get("prompt")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("eval case requires a non-empty string 'id'")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"case {case_id!r} requires a non-empty string 'prompt'")
        scorers = data.get("scorers", [])
        if not isinstance(scorers, list) or not all(isinstance(s, dict) for s in scorers):
            raise ValueError(f"case {case_id!r}: 'scorers' must be a list of objects")
        tags = data.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError(f"case {case_id!r}: 'tags' must be a list of strings")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"case {case_id!r}: 'metadata' must be an object")
        return cls(
            id=case_id,
            prompt=prompt,
            scorers=tuple(scorers),
            tags=tuple(tags),
            metadata=dict(metadata),
        )


@dataclass(frozen=True)
class ModelResponse:
    """What a model adapter returns for one prompt."""

    text: str
    model: str = "unknown"
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class ScorerResult:
    scorer: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    prompt: str
    response_text: str
    passed: bool
    scorer_results: tuple[ScorerResult, ...]
    latency_ms: float
    cost_usd: float
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["scorer_results"] = [r.to_dict() for r in self.scorer_results]
        data["tags"] = list(self.tags)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaseResult":
        return cls(
            case_id=data["case_id"],
            prompt=data.get("prompt", ""),
            response_text=data.get("response_text", ""),
            passed=bool(data["passed"]),
            scorer_results=tuple(
                ScorerResult(
                    scorer=r["scorer"],
                    passed=bool(r["passed"]),
                    detail=r.get("detail", ""),
                )
                for r in data.get("scorer_results", [])
            ),
            latency_ms=float(data.get("latency_ms", 0.0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            tags=tuple(data.get("tags", [])),
        )


@dataclass(frozen=True)
class RunResult:
    """Aggregate outcome of running a dataset against one model."""

    run_name: str
    model: str
    created_at: str
    cases: tuple[CaseResult, ...]

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def failed_count(self) -> int:
        return self.total - self.passed_count

    @property
    def pass_rate(self) -> float:
        return self.passed_count / self.total if self.total else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return sum(c.latency_ms for c in self.cases) / self.total if self.total else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.cases)

    def case_map(self) -> dict[str, CaseResult]:
        return {c.case_id: c for c in self.cases}

    def summary(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "model": self.model,
            "created_at": self.created_at,
            "total": self.total,
            "passed": self.passed_count,
            "failed": self.failed_count,
            "pass_rate": round(self.pass_rate, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "total_cost_usd": round(self.total_cost_usd, 6),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "cases": [c.to_dict() for c in self.cases],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunResult":
        summary = data.get("summary", {})
        return cls(
            run_name=summary.get("run_name", "run"),
            model=summary.get("model", "unknown"),
            created_at=summary.get("created_at", ""),
            cases=tuple(CaseResult.from_dict(c) for c in data.get("cases", [])),
        )
