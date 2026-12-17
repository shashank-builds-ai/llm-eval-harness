"""JSON and self-contained HTML report generation (original markup/CSS)."""

from __future__ import annotations

import html
import json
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
