import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval_harness.cli import main
from llm_eval_harness.engine import run_cases
from llm_eval_harness.models import OpenAICompatibleModel, ScriptedModel
from llm_eval_harness.report import load_run_json, run_to_html, run_to_json
from llm_eval_harness.sample import SAMPLE_CASES, sample_model
from llm_eval_harness.types import EvalCase


class ScriptedModelTests(unittest.TestCase):
    def test_first_rule_wins_case_insensitive(self):
        model = ScriptedModel(rules=[("HELLO", "first"), ("hello world", "second")])
        self.assertEqual(model.generate("say hello world").text, "first")

    def test_fallback_and_determinism(self):
        model = ScriptedModel(fallback="dunno")
        self.assertEqual(model.generate("???").text, model.generate("???").text)

    def test_synthetic_latency_cost_reported(self):
        response = ScriptedModel(latency_ms=7, cost_usd=0.002).generate("hi")
        self.assertEqual((response.latency_ms, response.cost_usd), (7, 0.002))


class HttpAdapterTests(unittest.TestCase):
    def test_mock_transport_round_trip(self):
        captured = {}

        def fake_transport(url, headers, payload):
            captured.update(url=url, headers=headers, payload=payload)
            return {
                "choices": [{"message": {"content": "Paris"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }

        model = OpenAICompatibleModel(
            base_url="https://example.invalid/v1", model="demo-model",
            price_per_1k_tokens_usd=1.0, transport=fake_transport,
        )
        with mock.patch.dict(os.environ, {"LLM_EVAL_API_KEY": "test-key-not-real"}):
            response = model.generate("Capital of France?")
        self.assertEqual(response.text, "Paris")
        self.assertEqual(captured["url"], "https://example.invalid/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test-key-not-real")
        self.assertEqual(captured["payload"]["temperature"], 0)
        self.assertAlmostEqual(response.cost_usd, 0.012)

    def test_unexpected_shape_raises(self):
        model = OpenAICompatibleModel(
            base_url="https://example.invalid/v1", model="m",
            transport=lambda url, headers, payload: {"nope": True},
        )
        with self.assertRaises(RuntimeError):
            model.generate("hi")

    def test_no_key_no_auth_header(self):
        captured = {}

        def fake_transport(url, headers, payload):
            captured.update(headers=headers)
            return {"choices": [{"message": {"content": "ok"}}]}

        model = OpenAICompatibleModel(
            base_url="https://example.invalid/v1", model="m",
            api_key_env="LLM_EVAL_DEFINITELY_UNSET", transport=fake_transport,
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_EVAL_DEFINITELY_UNSET", None)
            model.generate("hi")
        self.assertNotIn("Authorization", captured["headers"])


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.run = run_cases(SAMPLE_CASES, sample_model(), run_name="demo",
                             created_at="2026-01-01T00:00:00+00:00")

    def test_json_round_trip(self):
        restored = load_run_json(run_to_json(self.run))
        self.assertEqual(restored.passed_count, self.run.passed_count)
        self.assertEqual([c.case_id for c in restored.cases],
                         [c.case_id for c in self.run.cases])

    def test_json_is_valid_and_has_summary(self):
        data = json.loads(run_to_json(self.run))
        self.assertEqual(data["summary"]["total"], 6)
        self.assertEqual(len(data["cases"]), 6)

    def test_html_contains_results_and_escapes(self):
        evil = EvalCase(id="x<script>", prompt="<b>hi</b>",
                        scorers=({"type": "contains", "value": "hi"},))
        run = run_cases([evil], ScriptedModel(rules=[("hi", "<script>alert(1)</script> hi")]))
        page = run_to_html(run)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script>alert", page)
        self.assertIn("PASS", page)

    def test_html_shows_pass_rate_card(self):
        self.assertIn("83%", run_to_html(self.run))


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_demo_command(self):
        code, out, _ = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("5/6 passed", out)
        self.assertIn("[FAIL] refund-policy", out)

    def test_run_command_writes_reports_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = Path(tmp) / "cases.jsonl"
            cases.write_text(
                '{"id": "a", "prompt": "What is the capital of France?", '
                '"scorers": [{"type": "exact", "value": "Paris"}]}\n',
                encoding="utf-8",
            )
            report_json = Path(tmp) / "run.json"
            report_html = Path(tmp) / "run.html"
            code, out, _ = self.run_cli(
                ["run", str(cases), "--json", str(report_json), "--html", str(report_html)]
            )
            self.assertEqual(code, 0)
            self.assertTrue(report_json.exists() and report_html.exists())
            self.assertEqual(json.loads(report_json.read_text())["summary"]["passed"], 1)

    def test_run_command_failure_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = Path(tmp) / "cases.jsonl"
            cases.write_text(
                '{"id": "a", "prompt": "unanswerable", '
                '"scorers": [{"type": "exact", "value": "never"}]}\n',
                encoding="utf-8",
            )
            code, _, _ = self.run_cli(["run", str(cases)])
            self.assertEqual(code, 1)

    def test_compare_command_detects_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = run_cases(SAMPLE_CASES, sample_model(), run_name="base")
            worse_model = ScriptedModel(fallback="I don't know.", name="worse")
            cand = run_cases(SAMPLE_CASES, worse_model, run_name="cand")
            base_path = Path(tmp) / "base.json"
            cand_path = Path(tmp) / "cand.json"
            base_path.write_text(run_to_json(base), encoding="utf-8")
            cand_path.write_text(run_to_json(cand), encoding="utf-8")
            code, out, _ = self.run_cli(["compare", str(base_path), str(cand_path)])
            self.assertEqual(code, 1)
            self.assertIn("Regressed:", out)
            self.assertIn("capital-france", out)

    def test_compare_no_regression_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = run_cases(SAMPLE_CASES, sample_model(), run_name="same")
            path = Path(tmp) / "run.json"
            path.write_text(run_to_json(run), encoding="utf-8")
            code, out, _ = self.run_cli(["compare", str(path), str(path)])
            self.assertEqual(code, 0)
            self.assertIn("delta: +0%", out)

    def test_missing_dataset_is_clean_error(self):
        code, _, err = self.run_cli(["run", "/nonexistent/cases.jsonl"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
