import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval_harness import bootstrap_ci, paired_comparison, pass_rate_ci
from llm_eval_harness.types import CaseResult, RunResult


def make_run(name, outcomes):
    """outcomes: dict case_id -> passed bool."""
    return RunResult(
        run_name=name,
        model="fake",
        created_at="2026-01-01T00:00:00+00:00",
        cases=tuple(
            CaseResult(
                case_id=case_id,
                prompt=f"prompt {case_id}",
                response_text="ok" if passed else "nope",
                passed=passed,
                scorer_results=(),
                latency_ms=1.0,
                cost_usd=0.0,
            )
            for case_id, passed in outcomes.items()
        ),
    )


class BootstrapCiTests(unittest.TestCase):
    def test_deterministic_for_fixed_seed(self):
        values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        first = bootstrap_ci(values, seed=42)
        second = bootstrap_ci(values, seed=42)
        self.assertEqual(first, second)

    def test_interval_brackets_estimate_and_stays_in_range(self):
        ci = bootstrap_ci([1.0] * 8 + [0.0] * 2, seed=1)
        self.assertAlmostEqual(ci.estimate, 0.8)
        self.assertLessEqual(ci.lower, ci.estimate)
        self.assertLessEqual(ci.estimate, ci.upper)
        self.assertGreaterEqual(ci.lower, 0.0)
        self.assertLessEqual(ci.upper, 1.0)
        self.assertEqual(ci.n, 10)

    def test_more_data_narrows_interval(self):
        small = bootstrap_ci([1.0] * 8 + [0.0] * 2, seed=3)
        large = bootstrap_ci([1.0] * 800 + [0.0] * 200, seed=3)
        self.assertLess(large.width, small.width / 2)

    def test_degenerate_all_pass_interval_is_a_point(self):
        ci = bootstrap_ci([1.0] * 20, seed=0)
        self.assertEqual((ci.lower, ci.estimate, ci.upper), (1.0, 1.0, 1.0))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            bootstrap_ci([])
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0, float("nan")])
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0, 0.0], confidence=1.0)
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0, 0.0], resamples=10)

    def test_pass_rate_ci_matches_run(self):
        run = make_run("r", {f"c{i}": i < 7 for i in range(10)})
        ci = pass_rate_ci(run, seed=5)
        self.assertAlmostEqual(ci.estimate, run.pass_rate)
        self.assertTrue(ci.contains(run.pass_rate))
        with self.assertRaises(ValueError):
            pass_rate_ci(make_run("empty", {}))


class PairedComparisonTests(unittest.TestCase):
    def test_identical_runs_have_zero_diff_and_no_wins(self):
        outcomes = {f"c{i}": i % 2 == 0 for i in range(20)}
        result = paired_comparison(make_run("base", outcomes),
                                   make_run("cand", outcomes), seed=0)
        self.assertEqual(result.mean_diff, 0.0)
        self.assertEqual((result.wins, result.losses, result.ties), (0, 0, 20))
        self.assertEqual(result.win_rate, 0.0)
        self.assertFalse(result.significant)

    def test_candidate_improvement_counts_and_interval(self):
        baseline = make_run("base", {f"c{i}": i < 50 for i in range(100)})
        candidate = make_run("cand", {f"c{i}": i < 80 for i in range(100)})
        result = paired_comparison(baseline, candidate, seed=7)
        self.assertEqual((result.wins, result.losses, result.ties), (30, 0, 70))
        self.assertAlmostEqual(result.mean_diff, 0.30)
        self.assertAlmostEqual(result.win_rate, 0.30)
        self.assertAlmostEqual(
            result.win_rate + result.loss_rate + result.tie_rate, 1.0)
        self.assertGreater(result.diff_ci.lower, 0.0)
        self.assertTrue(result.significant)
        payload = result.to_dict()
        self.assertEqual(payload["n_paired"], 100)
        self.assertTrue(payload["significant"])

    def test_only_shared_cases_are_paired(self):
        baseline = make_run("base", {"a": True, "b": False, "only-base": True})
        candidate = make_run("cand", {"a": True, "b": True, "only-cand": False})
        result = paired_comparison(baseline, candidate, seed=0)
        self.assertEqual(result.n_paired, 2)
        self.assertEqual((result.wins, result.losses, result.ties), (1, 0, 1))
        self.assertAlmostEqual(result.mean_diff, 0.5)

    def test_no_shared_cases_raises(self):
        with self.assertRaises(ValueError):
            paired_comparison(make_run("base", {"a": True}),
                              make_run("cand", {"b": True}))


if __name__ == "__main__":
    unittest.main()
