"""Bootstrap uncertainty for aggregate scores and paired run comparison.

A pass rate from a small dataset is a point estimate, not a fact: 8/10 and
80/100 both read as 80%, but only one of them rules out a true rate of 55%.
This module attaches percentile bootstrap confidence intervals to aggregate
scores and to the *paired* difference between two runs over their shared
cases, so "candidate beats baseline by 6 points" comes with the interval
that says whether the gap could plausibly be noise.

Everything is standard library only and deterministic for a given ``seed``:
resampling uses a private ``random.Random(seed)`` instance, never global
random state, so the same inputs always produce the same interval.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .types import RunResult

DEFAULT_RESAMPLES = 2000
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class ConfidenceInterval:
    """A percentile bootstrap interval around an aggregate estimate."""

    estimate: float
    lower: float
    upper: float
    confidence: float
    n: int
    resamples: int

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": round(self.estimate, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "confidence": self.confidence,
            "n": self.n,
            "resamples": self.resamples,
        }


def _validate(confidence: float, resamples: int) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1), e.g. 0.95")
    if resamples < 100:
        raise ValueError("resamples must be at least 100 for a stable interval")


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted sequence."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[int(pos)])
    frac = pos - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def _bootstrap_interval(
    values: Sequence[float],
    estimate: float,
    *,
    confidence: float,
    resamples: int,
    seed: int,
    statistic: Callable[[Sequence[float]], float],
) -> ConfidenceInterval:
    _validate(confidence, resamples)
    n = len(values)
    if n == 0:
        raise ValueError("cannot bootstrap an interval from zero observations")
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        draws.append(statistic(sample))
    draws.sort()
    alpha = 1.0 - confidence
    return ConfidenceInterval(
        estimate=estimate,
        lower=_quantile(draws, alpha / 2),
        upper=_quantile(draws, 1 - alpha / 2),
        confidence=confidence,
        n=n,
        resamples=resamples,
    )


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for the mean of ``values``.

    Works for any per-case numeric score (0/1 pass indicators, latencies,
    costs, graded scores). Deterministic for a fixed ``seed``.
    """
    cleaned = [float(v) for v in values]
    if not cleaned:
        raise ValueError("cannot bootstrap an interval from zero observations")
    if not all(math.isfinite(v) for v in cleaned):
        raise ValueError("values must all be finite numbers")
    return _bootstrap_interval(
        cleaned,
        sum(cleaned) / len(cleaned),
        confidence=confidence,
        resamples=resamples,
        seed=seed,
        statistic=lambda sample: sum(sample) / len(sample),
    )


def pass_rate_ci(
    run: RunResult,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> ConfidenceInterval:
    """Bootstrap CI for a run's pass rate (resampling cases with replacement)."""
    if run.total == 0:
        raise ValueError("cannot compute a pass-rate interval for an empty run")
    return bootstrap_ci(
        [1.0 if case.passed else 0.0 for case in run.cases],
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )


@dataclass(frozen=True)
class PairedComparison:
    """Paired candidate-vs-baseline comparison over shared case ids.

    Pairing matters: both runs saw the same cases, so the per-case
    difference (candidate passed minus baseline passed, in {-1, 0, +1})
    removes case-difficulty variance that two independent pass-rate
    intervals would keep. ``win_rate``/``loss_rate``/``tie_rate`` are
    shares of all paired cases and sum to 1.
    """

    baseline_name: str
    candidate_name: str
    n_paired: int
    wins: int    # candidate passed, baseline failed
    losses: int  # candidate failed, baseline passed
    ties: int    # both passed or both failed
    mean_diff: float  # candidate pass rate - baseline pass rate, paired cases
    diff_ci: ConfidenceInterval

    @property
    def win_rate(self) -> float:
        return self.wins / self.n_paired if self.n_paired else 0.0

    @property
    def loss_rate(self) -> float:
        return self.losses / self.n_paired if self.n_paired else 0.0

    @property
    def tie_rate(self) -> float:
        return self.ties / self.n_paired if self.n_paired else 0.0

    @property
    def significant(self) -> bool:
        """True when the interval for the mean difference excludes zero."""
        return not self.diff_ci.contains(0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline_name,
            "candidate": self.candidate_name,
            "n_paired": self.n_paired,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "win_rate": round(self.win_rate, 4),
            "loss_rate": round(self.loss_rate, 4),
            "tie_rate": round(self.tie_rate, 4),
            "mean_diff": round(self.mean_diff, 4),
            "diff_ci": self.diff_ci.to_dict(),
            "significant": self.significant,
        }


def paired_comparison(
    baseline: RunResult,
    candidate: RunResult,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> PairedComparison:
    """Mean pass-rate difference with a paired bootstrap CI and win rate.

    Only case ids present in both runs are paired; cases unique to one run
    are ignored here (``compare_runs`` reports those separately). Raises
    ``ValueError`` when the runs share no cases.
    """
    base = baseline.case_map()
    cand = candidate.case_map()
    shared = sorted(base.keys() & cand.keys())
    if not shared:
        raise ValueError("runs share no case ids; nothing to pair")
    diffs = [
        (1.0 if cand[case_id].passed else 0.0)
        - (1.0 if base[case_id].passed else 0.0)
        for case_id in shared
    ]
    ci = bootstrap_ci(diffs, confidence=confidence, resamples=resamples, seed=seed)
    return PairedComparison(
        baseline_name=baseline.run_name,
        candidate_name=candidate.run_name,
        n_paired=len(shared),
        wins=sum(1 for d in diffs if d > 0),
        losses=sum(1 for d in diffs if d < 0),
        ties=sum(1 for d in diffs if d == 0),
        mean_diff=ci.estimate,
        diff_ci=ci,
    )
