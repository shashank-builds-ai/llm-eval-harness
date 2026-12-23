"""JUnit XML export: CI mapping of passes, scorer failures, model errors."""

import io
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval_harness.cli import main
from llm_eval_harness.engine import run_cases
from llm_eval_harness.models import ScriptedModel
from llm_eval_harness.report import run_to_junit_xml
from llm_eval_harness.sample import SAMPLE_CASES, sample_model
from llm_eval_harness.types import CaseResult, EvalCase, RunResult, ScorerResult


def case(case_id, passed, scorers=(), tags=(), latency_ms=250.0,
         prompt="prompt?", response="answer", cost_usd=0.001):
    return CaseResult(
        case_id=case_id, prompt=prompt, response_text=response,
        passed=passed, scorer_results=tuple(scorers),
        latency_ms=latency_ms, cost_usd=cost_usd, tags=tuple(tags),
    )


def run_of(cases, name="candidate"):
    return RunResult(run_name=name, model="fake-model",
                     created_at="2026-01-01T00:00:00+00:00", cases=tuple(cases))


class JUnitReportTests(unittest.TestCase):
    def test_suite_counts_times_and_properties(self):
        run = run_of([
            case("ok", True, [ScorerResult("exact", True)], tags=["geo"]),
            case("bad", False, [ScorerResult("contains", False, "missing 'x'")]),
        ])
        root = ET.fromstring(run_to_junit_xml(run))
        self.assertEqual(root.tag, "testsuite")
        self.assertEqual(root.attrib["name"], "candidate")
        self.assertEqual(root.attrib["tests"], "2")
        self.assertEqual(root.attrib["failures"], "1")
        self.assertEqual(root.attrib["errors"], "0")
        self.assertEqual(root.attrib["time"], "0.500")  # 2 x 250ms, in seconds
        self.assertEqual(root.attrib["timestamp"], "2026-01-01T00:00:00+00:00")
        props = {p.attrib["name"]: p.attrib["value"]
                 for p in root.find("properties")}
        self.assertEqual(props["model"], "fake-model")
        self.assertEqual(props["pass_rate"], "0.5000")
        self.assertEqual(props["total_cost_usd"], "0.002000")

    def test_passing_case_has_no_failure_element_and_tag_classname(self):
        run = run_of([case("ok", True, tags=["geo", "easy"])])
        testcase = ET.fromstring(run_to_junit_xml(run)).find("testcase")
        self.assertEqual(testcase.attrib["classname"], "geo.easy")
        self.assertEqual(testcase.attrib["name"], "ok")
        self.assertEqual(testcase.attrib["time"], "0.250")
        self.assertIsNone(testcase.find("failure"))
        self.assertIsNone(testcase.find("error"))

    def test_untagged_case_classname_falls_back_to_run_name(self):
        run = run_of([case("ok", True)], name="nightly")
        testcase = ET.fromstring(run_to_junit_xml(run)).find("testcase")
        self.assertEqual(testcase.attrib["classname"], "nightly")

    def test_scorer_failure_message_and_body_carry_all_failing_scorers(self):
        run = run_of([case(
            "bad", False,
            [ScorerResult("exact", True),
             ScorerResult("contains", False, "missing 'receipt'"),
             ScorerResult("regex", False, "no match")],
            prompt="refund?", response="30 days",
        )])
        failure = ET.fromstring(run_to_junit_xml(run)).find("testcase/failure")
        self.assertEqual(failure.attrib["type"], "scorer_failure")
        self.assertEqual(failure.attrib["message"],
                         "contains: missing 'receipt'")
        self.assertIn("regex: no match", failure.text)
        self.assertIn("Prompt: refund?", failure.text)
        self.assertIn("Response: 30 days", failure.text)
        self.assertNotIn("exact", failure.text)  # passing scorers omitted

    def test_model_error_is_error_not_failure(self):
        class ExplodingModel:
            name = "exploding"

            def generate(self, prompt):
                raise RuntimeError("endpoint down")

        run = run_cases(
            [EvalCase(id="c1", prompt="hi",
                      scorers=({"type": "exact", "value": "x"},))],
            ExplodingModel(), run_name="boom",
        )
        root = ET.fromstring(run_to_junit_xml(run))
        self.assertEqual(root.attrib["errors"], "1")
        self.assertEqual(root.attrib["failures"], "0")
        error = root.find("testcase/error")
        self.assertEqual(error.attrib["type"], "model_error")
        self.assertIn("endpoint down", error.attrib["message"])

    def test_markup_and_control_characters_cannot_break_xml(self):
        run = run_of([case(
            'bad"><script>', False,
            [ScorerResult("contains", False, "missing <b> & 'quotes'")],
            prompt="a < b & c", response="null\x00byte\x07bell",
        )])
        xml = run_to_junit_xml(run)
        root = ET.fromstring(xml)  # must parse despite hostile content
        self.assertNotIn("\x00", xml)
        self.assertNotIn("\x07", xml)
        failure = root.find("testcase/failure")
        self.assertIn("missing <b> & 'quotes'", failure.attrib["message"])
        self.assertIn("nullbytebell", failure.text)

    def test_empty_run_renders_valid_zero_test_suite(self):
        root = ET.fromstring(run_to_junit_xml(run_of([])))
        self.assertEqual(root.attrib["tests"], "0")
        self.assertEqual(root.attrib["failures"], "0")
        self.assertEqual(root.attrib["time"], "0.000")
        self.assertEqual(root.findall("testcase"), [])

    def test_custom_suite_name(self):
        root = ET.fromstring(run_to_junit_xml(run_of([]), suite_name="ci/evals"))
        self.assertEqual(root.attrib["name"], "ci/evals")

    def test_demo_run_maps_known_failure(self):
        run = run_cases(SAMPLE_CASES, sample_model(), run_name="demo")
        root = ET.fromstring(run_to_junit_xml(run))
        self.assertEqual(root.attrib["tests"], "6")
        self.assertEqual(root.attrib["failures"], "1")
        failed = [tc.attrib["name"] for tc in root.findall("testcase")
                  if tc.find("failure") is not None]
        self.assertEqual(failed, ["refund-policy"])

    def test_cli_demo_and_run_write_junit_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            demo_xml = Path(tmp) / "demo.xml"
            with redirect_stdout(io.StringIO()):
                code = main(["demo", "--junit", str(demo_xml)])
            self.assertEqual(code, 0)
            root = ET.fromstring(demo_xml.read_text(encoding="utf-8"))
            self.assertEqual(root.attrib["tests"], "6")

            cases = Path(tmp) / "cases.jsonl"
            cases.write_text(
                '{"id": "cap", "prompt": "capital of france", '
                '"scorers": [{"type": "exact", "value": "Paris"}]}\n',
                encoding="utf-8",
            )
            run_xml = Path(tmp) / "run.xml"
            with redirect_stdout(io.StringIO()):
                code = main(["run", str(cases), "--junit", str(run_xml)])
            self.assertEqual(code, 0)
            root = ET.fromstring(run_xml.read_text(encoding="utf-8"))
            self.assertEqual(root.attrib["tests"], "1")
            self.assertEqual(root.attrib["failures"], "0")


if __name__ == "__main__":
    unittest.main()
