"""Regression comparison between two runs of (ideally) the same dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .types import RunResult


@dataclass(frozen=True)
class Comparison:
    baseline_name: str
    candidate_name: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    improved: tuple[str, ...]  # failed in baseline, passed in candidate
    regressed: tuple[str, ...]  # passed in baseline, failed in candidate
    unchanged_pass: tuple[str, ...]
    unchanged_fail: tuple[str, ...]
    only_in_baseline: tuple[str, ...]
    only_in_candidate: tuple[str, ...]
    mean_latency_delta_ms: float
    total_cost_delta_usd: float

    @property
    def pass_rate_delta(self) -> float:
        return self.candidate_pass_rate - self.baseline_pass_rate

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline_name,
            "candidate": self.candidate_name,
            "baseline_pass_rate": round(self.baseline_pass_rate, 4),
            "candidate_pass_rate": round(self.candidate_pass_rate, 4),
            "pass_rate_delta": round(self.pass_rate_delta, 4),
            "improved": list(self.improved),
            "regressed": list(self.regressed),
            "unchanged_pass": list(self.unchanged_pass),
            "unchanged_fail": list(self.unchanged_fail),
            "only_in_baseline": list(self.only_in_baseline),
            "only_in_candidate": list(self.only_in_candidate),
            "mean_latency_delta_ms": round(self.mean_latency_delta_ms, 2),
            "total_cost_delta_usd": round(self.total_cost_delta_usd, 6),
        }


def compare_runs(baseline: RunResult, candidate: RunResult) -> Comparison:
    base = baseline.case_map()
    cand = candidate.case_map()
    improved, regressed, unchanged_pass, unchanged_fail = [], [], [], []
    for case_id in sorted(base.keys() & cand.keys()):
        was, now = base[case_id].passed, cand[case_id].passed
        if now and not was:
            improved.append(case_id)
        elif was and not now:
            regressed.append(case_id)
        elif was and now:
            unchanged_pass.append(case_id)
        else:
            unchanged_fail.append(case_id)
    return Comparison(
        baseline_name=baseline.run_name,
        candidate_name=candidate.run_name,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        improved=tuple(improved),
        regressed=tuple(regressed),
        unchanged_pass=tuple(unchanged_pass),
        unchanged_fail=tuple(unchanged_fail),
        only_in_baseline=tuple(sorted(base.keys() - cand.keys())),
        only_in_candidate=tuple(sorted(cand.keys() - base.keys())),
        mean_latency_delta_ms=candidate.mean_latency_ms - baseline.mean_latency_ms,
        total_cost_delta_usd=candidate.total_cost_usd - baseline.total_cost_usd,
    )
