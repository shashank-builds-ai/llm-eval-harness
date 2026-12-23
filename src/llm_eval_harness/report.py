"""JSON, HTML, and JUnit XML report generation (original markup/CSS)."""

from __future__ import annotations

import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from .compare import Comparison
from .types import RunResult


def run_to_json(run: RunResult, *, indent: int = 2) -> str:
    return json.dumps(run.to_dict(), indent=indent, ensure_ascii=False)


def load_run_json(text: str) -> RunResult:
    return RunResult.from_dict(json.loads(text))


def load_run_file(path: str | Path) -> RunResult:
    return load_run_json(Path(path).read_text(encoding="utf-8"))


def comparison_to_json(comparison: Comparison, *, indent: int = 2) -> str:
    return json.dumps(comparison.to_dict(), indent=indent, ensure_ascii=False)


_CSS = """
body { font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; margin: 2rem auto;
       max-width: 960px; padding: 0 1rem; color: #1b2430; background: #f7f8fa; }
h1 { font-size: 1.5rem; } .meta { color: #5a6a7a; margin-bottom: 1rem; }
.cards { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }
.card { background: #fff; border: 1px solid #dde3ea; border-radius: 10px;
        padding: 0.9rem 1.2rem; min-width: 130px; }
.card .num { font-size: 1.6rem; font-weight: 700; }
.card .lbl { color: #5a6a7a; font-size: 0.8rem; text-transform: uppercase; letter-spacing: .04em; }
table { width: 100%; border-collapse: collapse; background: #fff; }
th, td { border: 1px solid #dde3ea; padding: 0.55rem 0.7rem; text-align: left;
         vertical-align: top; font-size: 0.92rem; }
th { background: #16233f; color: #f5f0e1; }
.pass { color: #137333; font-weight: 700; } .fail { color: #b3261e; font-weight: 700; }
code { background: #eef1f5; padding: 0 .3rem; border-radius: 4px; }
.detail { color: #5a6a7a; font-size: 0.85rem; }
""".strip()


def run_to_html(run: RunResult) -> str:
    summary = run.summary()
    rows = []
    for case in run.cases:
        status = '<span class="pass">PASS</span>' if case.passed else '<span class="fail">FAIL</span>'
        scorers = "<br/>".join(
            f"{'✅' if r.passed else '❌'} <code>{html.escape(r.scorer)}</code>"
            + (f' <span class="detail">{html.escape(r.detail)}</span>' if r.detail else "")
            for r in case.scorer_results
        )
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(case.case_id)}</code></td>"
            f"<td>{status}</td>"
            f"<td>{html.escape(case.prompt)}</td>"
            f"<td>{html.escape(case.response_text)}</td>"
            f"<td>{scorers}</td>"
            f"<td>{case.latency_ms:g} ms</td>"
            "</tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/>
<title>Eval report — {html.escape(run.run_name)}</title>
<style>{_CSS}</style></head>
<body>
<h1>LLM eval report: {html.escape(run.run_name)}</h1>
<div class="meta">Model <code>{html.escape(run.model)}</code> · {html.escape(run.created_at)}</div>
<div class="cards">
  <div class="card"><div class="num">{summary['pass_rate']:.0%}</div><div class="lbl">Pass rate</div></div>
  <div class="card"><div class="num">{summary['passed']}/{summary['total']}</div><div class="lbl">Cases passed</div></div>
  <div class="card"><div class="num">{summary['mean_latency_ms']:g} ms</div><div class="lbl">Mean latency</div></div>
  <div class="card"><div class="num">${summary['total_cost_usd']:g}</div><div class="lbl">Total cost</div></div>
</div>
<table>
<tr><th>Case</th><th>Result</th><th>Prompt</th><th>Response</th><th>Scorers</th><th>Latency</th></tr>
{''.join(rows)}
</table>
</body>
</html>
"""


def _xml_safe(text: object) -> str:
    """Strip characters XML 1.0 forbids, so model output can't break CI parsing.

    ElementTree escapes markup characters but happily emits raw control
    bytes (e.g. a stray ``\x00`` in a model response), which strict
    JUnit consumers (Jenkins, GitLab, Azure DevOps) reject wholesale.
    """
    return "".join(
        char
        for char in str(text)
        if char in "\t\n\r" or (ord(char) >= 0x20 and ord(char) not in (0xFFFE, 0xFFFF))
    )


def run_to_junit_xml(run: RunResult, *, suite_name: str | None = None) -> str:
    """Render a run as JUnit XML for CI test reporters.

    Mapping: one ``<testcase>`` per eval case (``classname`` from its
    tags, falling back to the run name; ``time`` from latency), a
    ``<failure>`` per case whose scorers failed (message = first
    failing scorer, body = every failing scorer plus prompt/response),
    and an ``<error>`` instead when the model itself raised (the
    engine's ``model_error`` scorer) -- CI distinguishes "the model
    broke" from "the answer was wrong", and so should the report.
    Suite-level ``<properties>`` carry model, pass rate, and cost so
    the numbers survive into CI artifacts. An empty run renders a
    valid zero-test suite rather than raising.
    """
    failures = errors = 0
    suite = ET.Element("testsuite", {
        "name": _xml_safe(suite_name or run.run_name),
        "tests": str(run.total),
        "skipped": "0",
        "time": f"{sum(c.latency_ms for c in run.cases) / 1000:.3f}",
    })
    if run.created_at:
        suite.set("timestamp", _xml_safe(run.created_at))
    properties = ET.SubElement(suite, "properties")
    for name, value in (
        ("run_name", run.run_name),
        ("model", run.model),
        ("pass_rate", f"{run.pass_rate:.4f}"),
        ("total_cost_usd", f"{run.total_cost_usd:.6f}"),
    ):
        ET.SubElement(properties, "property",
                      {"name": name, "value": _xml_safe(value)})

    for case in run.cases:
        testcase = ET.SubElement(suite, "testcase", {
            "classname": _xml_safe(".".join(case.tags) or run.run_name),
            "name": _xml_safe(case.case_id),
            "time": f"{case.latency_ms / 1000:.3f}",
        })
        case_properties = ET.SubElement(testcase, "properties")
        ET.SubElement(case_properties, "property",
                      {"name": "cost_usd", "value": f"{case.cost_usd:.6f}"})
        if case.passed:
            continue
        failing = [r for r in case.scorer_results if not r.passed]
        model_error = next((r for r in failing if r.scorer == "model_error"), None)
        detail_lines = [
            f"{r.scorer}: {r.detail}" if r.detail else r.scorer for r in failing
        ]
        body = "\n".join([
            *detail_lines,
            "",
            f"Prompt: {case.prompt}",
            f"Response: {case.response_text}",
        ])
        if model_error is not None:
            errors += 1
            element = ET.SubElement(testcase, "error", {
                "message": _xml_safe(model_error.detail or "model error"),
                "type": "model_error",
            })
        else:
            failures += 1
            element = ET.SubElement(testcase, "failure", {
                "message": _xml_safe(detail_lines[0] if detail_lines else "case failed"),
                "type": "scorer_failure",
            })
        element.text = _xml_safe(body)

    suite.set("failures", str(failures))
    suite.set("errors", str(errors))
    ET.indent(suite, space="  ")
    return ET.tostring(suite, encoding="unicode", xml_declaration=True) + "\n"
