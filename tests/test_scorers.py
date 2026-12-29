import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval_harness.scorers import register_scorer, score
from llm_eval_harness.types import EvalCase, ModelResponse

CASE = EvalCase(id="c1", prompt="p")


def resp(text, latency=10.0, cost=0.001):
    return ModelResponse(text=text, latency_ms=latency, cost_usd=cost)


class ExactScorerTests(unittest.TestCase):
    def test_exact_pass_case_insensitive(self):
        self.assertTrue(score({"type": "exact", "value": "Paris"}, resp(" paris "), CASE).passed)

    def test_exact_fail_reports_detail(self):
        result = score({"type": "exact", "value": "Paris"}, resp("London"), CASE)
        self.assertFalse(result.passed)
        self.assertIn("Paris", result.detail)

    def test_exact_case_sensitive(self):
        spec = {"type": "exact", "value": "Paris", "case_sensitive": True}
        self.assertFalse(score(spec, resp("paris"), CASE).passed)

    def test_exact_collapses_whitespace(self):
        self.assertTrue(score({"type": "exact", "value": "New York"}, resp("New   York"), CASE).passed)

    def test_exact_requires_value(self):
        with self.assertRaises(ValueError):
            score({"type": "exact"}, resp("x"), CASE)


class ContainsScorerTests(unittest.TestCase):
    def test_contains_single(self):
        self.assertTrue(score({"type": "contains", "value": "refund"}, resp("A Refund policy"), CASE).passed)

    def test_contains_all_missing_one(self):
        spec = {"type": "contains", "values": ["30 days", "receipt"]}
        result = score(spec, resp("within 30 days"), CASE)
        self.assertFalse(result.passed)
        self.assertIn("receipt", result.detail)

    def test_contains_any_mode(self):
        spec = {"type": "contains", "values": ["cat", "dog"], "mode": "any"}
        self.assertTrue(score(spec, resp("hot dog"), CASE).passed)

    def test_contains_bad_mode(self):
        with self.assertRaises(ValueError):
            score({"type": "contains", "value": "x", "mode": "some"}, resp("x"), CASE)


class RegexScorerTests(unittest.TestCase):
    def test_regex_search(self):
        self.assertTrue(score({"type": "regex", "pattern": r"\d{4}"}, resp("year 2026 ok"), CASE).passed)

    def test_regex_case_flag(self):
        spec = {"type": "regex", "pattern": "hello", "flags": ["i"]}
        self.assertTrue(score(spec, resp("HELLO"), CASE).passed)

    def test_regex_no_match(self):
        self.assertFalse(score({"type": "regex", "pattern": "z+"}, resp("abc"), CASE).passed)

    def test_regex_invalid_pattern(self):
        with self.assertRaises(ValueError):
            score({"type": "regex", "pattern": "("}, resp("x"), CASE)

    def test_regex_unknown_flag(self):
        with self.assertRaises(ValueError):
            score({"type": "regex", "pattern": "x", "flags": ["q"]}, resp("x"), CASE)


class JsonSchemaScorerTests(unittest.TestCase):
    SPEC = {
        "type": "json_schema",
        "required": ["label", "confidence"],
        "types": {"label": "string", "confidence": "number"},
    }

    def test_valid_json_passes(self):
        self.assertTrue(score(self.SPEC, resp('{"label": "positive", "confidence": 0.9}'), CASE).passed)

    def test_missing_key_fails(self):
        result = score(self.SPEC, resp('{"label": "positive"}'), CASE)
        self.assertFalse(result.passed)
        self.assertIn("confidence", result.detail)

    def test_wrong_type_fails(self):
        self.assertFalse(score(self.SPEC, resp('{"label": "x", "confidence": "high"}'), CASE).passed)

    def test_bool_is_not_number(self):
        self.assertFalse(score(self.SPEC, resp('{"label": "x", "confidence": true}'), CASE).passed)

    def test_invalid_json_fails(self):
        self.assertFalse(score(self.SPEC, resp("not json"), CASE).passed)

    def test_non_object_json_fails(self):
        self.assertFalse(score(self.SPEC, resp("[1, 2]"), CASE).passed)

    def test_non_json_constants_fail(self):
        # NaN/Infinity are a Python json extension, not valid JSON; a model
        # emitting them has not produced parseable JSON output.
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(constant=constant):
                result = score(
                    self.SPEC,
                    resp('{"label": "x", "confidence": %s}' % constant),
                    CASE,
                )
                self.assertFalse(result.passed)
                self.assertIn("not valid JSON", result.detail)

    def test_nested_non_json_constant_fails(self):
        result = score(self.SPEC, resp('{"label": "x", "confidence": [NaN]}'), CASE)
        self.assertFalse(result.passed)

    def test_unknown_type_name_rejected(self):
        with self.assertRaises(ValueError):
            score({"type": "json_schema", "types": {"a": "funky"}}, resp("{}"), CASE)


class BudgetScorerTests(unittest.TestCase):
    def test_latency_within_budget(self):
        self.assertTrue(score({"type": "latency_budget", "max": 500}, resp("x", latency=12), CASE).passed)

    def test_latency_over_budget(self):
        result = score({"type": "latency_budget", "max": 5}, resp("x", latency=12), CASE)
        self.assertFalse(result.passed)
        self.assertIn("exceeds", result.detail)

    def test_cost_budget(self):
        self.assertTrue(score({"type": "cost_budget", "max": 0.01}, resp("x", cost=0.001), CASE).passed)
        self.assertFalse(score({"type": "cost_budget", "max": 0.0001}, resp("x", cost=0.001), CASE).passed)

    def test_budget_requires_max(self):
        with self.assertRaises(ValueError):
            score({"type": "cost_budget"}, resp("x"), CASE)

    def test_budget_rejects_non_finite_max(self):
        # A NaN budget would silently fail every case and an infinite one
        # would silently pass every case; both are config errors.
        for limit in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    score({"type": "latency_budget", "max": limit},
                          resp("x", latency=12), CASE)
                with self.assertRaises(ValueError):
                    score({"type": "cost_budget", "max": limit},
                          resp("x", cost=0.001), CASE)


class CallableScorerTests(unittest.TestCase):
    def test_registered_callable_bool(self):
        register_scorer("starts_with_yes", lambda r, c, s: r.text.startswith("Yes"))
        spec = {"type": "callable", "name": "starts_with_yes"}
        self.assertTrue(score(spec, resp("Yes, indeed"), CASE).passed)
        self.assertFalse(score(spec, resp("No"), CASE).passed)

    def test_unregistered_callable_rejected(self):
        with self.assertRaises(ValueError):
            score({"type": "callable", "name": "nope-not-registered"}, resp("x"), CASE)

    def test_unknown_scorer_type_rejected(self):
        with self.assertRaises(ValueError):
            score({"type": "vibes"}, resp("x"), CASE)


if __name__ == "__main__":
    unittest.main()
