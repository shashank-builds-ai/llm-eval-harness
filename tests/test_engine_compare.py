import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval_harness.compare import compare_runs
from llm_eval_harness.dataset import parse_jsonl
from llm_eval_harness.engine import run_cases
from llm_eval_harness.models import ScriptedModel
from llm_eval_harness.sample import SAMPLE_CASES, sample_model
from llm_eval_harness.types import EvalCase


def case(cid, value="ok"):
    return EvalCase(id=cid, prompt=f"prompt {cid}",
                    scorers=({"type": "exact", "value": value},))


class DatasetTests(unittest.TestCase):
    def test_parse_jsonl_skips_comments_and_blanks(self):
        text = '# comment\n\n{"id": "a", "prompt": "hi"}\n{"id": "b", "prompt": "yo"}\n'
        self.assertEqual([c.id for c in parse_jsonl(text)], ["a", "b"])

    def test_parse_jsonl_rejects_duplicate_ids(self):
        text = '{"id": "a", "prompt": "hi"}\n{"id": "a", "prompt": "again"}'
        with self.assertRaises(ValueError):
            parse_jsonl(text)

    def test_parse_jsonl_rejects_bad_json_with_line_number(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_jsonl('{"id": "a", "prompt": "hi"}\nnot json')

    def test_parse_jsonl_rejects_missing_prompt(self):
        with self.assertRaises(ValueError):
            parse_jsonl('{"id": "a"}')

    def test_parse_jsonl_empty_dataset_rejected(self):
        with self.assertRaises(ValueError):
            parse_jsonl("# only comments\n")


class EngineTests(unittest.TestCase):
    def test_run_pass_and_fail_counts(self):
        model = ScriptedModel(rules=[("prompt a", "ok")], fallback="nope")
        run = run_cases([case("a"), case("b")], model, run_name="t", created_at="2026-01-01T00:00:00+00:00")
        self.assertEqual((run.passed_count, run.failed_count, run.total), (1, 1, 2))
        self.assertEqual(run.pass_rate, 0.5)

    def test_case_without_scorers_fails_closed(self):
        run = run_cases([EvalCase(id="x", prompt="hi")], ScriptedModel())
        self.assertFalse(run.cases[0].passed)
        self.assertEqual(run.cases[0].scorer_results[0].scorer, "no_scorers")

    def test_model_error_captured_per_case(self):
        class Boom:
            name = "boom"

            def generate(self, prompt):
                raise RuntimeError("kaput")

        run = run_cases([case("a")], Boom())
        self.assertFalse(run.cases[0].passed)
        self.assertIn("kaput", run.cases[0].scorer_results[0].detail)

    def test_all_scorers_must_pass(self):
        c = EvalCase(id="m", prompt="hi", scorers=(
            {"type": "contains", "value": "hello"},
            {"type": "contains", "value": "world"},
        ))
        run = run_cases([c], ScriptedModel(rules=[("hi", "hello there")]))
        self.assertFalse(run.cases[0].passed)

    def test_sample_demo_expected_outcome(self):
        run = run_cases(SAMPLE_CASES, sample_model(), run_name="demo")
        # The refund case deliberately fails (missing "receipt").
        self.assertEqual((run.passed_count, run.total), (5, 6))
        failed = [c.case_id for c in run.cases if not c.passed]
        self.assertEqual(failed, ["refund-policy"])

    def test_summary_fields(self):
        run = run_cases([case("a")], ScriptedModel(rules=[("prompt a", "ok")]))
        summary = run.summary()
        self.assertEqual(summary["pass_rate"], 1.0)
        self.assertIn("mean_latency_ms", summary)
        self.assertIn("total_cost_usd", summary)


class CompareTests(unittest.TestCase):
    def _run(self, answers, name):
        model = ScriptedModel(rules=[(f"prompt {k}", v) for k, v in answers.items()],
                              fallback="nope", name=name)
        return run_cases([case("a"), case("b"), case("c")], model, run_name=name)

    def test_flips_detected(self):
        baseline = self._run({"a": "ok", "b": "nope", "c": "ok"}, "base")
        candidate = self._run({"a": "nope", "b": "ok", "c": "ok"}, "cand")
        cmp = compare_runs(baseline, candidate)
        self.assertEqual(cmp.improved, ("b",))
        self.assertEqual(cmp.regressed, ("a",))
        self.assertEqual(cmp.unchanged_pass, ("c",))
        self.assertTrue(cmp.has_regressions)
        self.assertAlmostEqual(cmp.pass_rate_delta, 0.0)

    def test_pass_rate_delta_positive(self):
        baseline = self._run({"a": "ok"}, "base")
        candidate = self._run({"a": "ok", "b": "ok", "c": "ok"}, "cand")
        cmp = compare_runs(baseline, candidate)
        self.assertGreater(cmp.pass_rate_delta, 0)
        self.assertFalse(cmp.has_regressions)

    def test_missing_cases_reported(self):
        baseline = run_cases([case("a"), case("b")], ScriptedModel(fallback="ok"))
        candidate = run_cases([case("a"), case("z")], ScriptedModel(fallback="ok"))
        cmp = compare_runs(baseline, candidate)
        self.assertEqual(cmp.only_in_baseline, ("b",))
        self.assertEqual(cmp.only_in_candidate, ("z",))

    def test_comparison_to_dict(self):
        baseline = self._run({"a": "ok"}, "base")
        candidate = self._run({"a": "ok", "b": "ok"}, "cand")
        data = compare_runs(baseline, candidate).to_dict()
        self.assertEqual(data["improved"], ["b"])
        self.assertIn("pass_rate_delta", data)


if __name__ == "__main__":
    unittest.main()
