"""Command-line interface: ``llm-eval demo|run|compare``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compare import compare_runs
from .dataset import load_jsonl
from .engine import run_cases
from .models import OpenAICompatibleModel, ScriptedModel
from .report import (comparison_to_json, load_run_file, run_to_html,
                     run_to_json, run_to_junit_xml)
from .sample import SAMPLE_CASES, sample_model
from .types import RunResult


def _print_summary(run: RunResult) -> None:
    s = run.summary()
    print(f"Run '{s['run_name']}' on model '{s['model']}': "
          f"{s['passed']}/{s['total']} passed ({s['pass_rate']:.0%}), "
          f"mean latency {s['mean_latency_ms']:g} ms, total cost ${s['total_cost_usd']:g}")
    for case in run.cases:
        mark = "PASS" if case.passed else "FAIL"
        print(f"  [{mark}] {case.case_id}")
        if not case.passed:
            for result in case.scorer_results:
                if not result.passed and result.detail:
                    print(f"         {result.scorer}: {result.detail}")


def _write_reports(
    run: RunResult,
    json_path: str | None,
    html_path: str | None,
    junit_path: str | None = None,
) -> None:
    if json_path:
        Path(json_path).write_text(run_to_json(run) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {json_path}")
    if html_path:
        Path(html_path).write_text(run_to_html(run), encoding="utf-8")
        print(f"Wrote HTML report: {html_path}")
    if junit_path:
        Path(junit_path).write_text(run_to_junit_xml(run), encoding="utf-8")
        print(f"Wrote JUnit XML report: {junit_path}")


def _cmd_demo(args: argparse.Namespace) -> int:
    run = run_cases(SAMPLE_CASES, sample_model(), run_name="demo")
    _print_summary(run)
    _write_reports(run, args.json, args.html, args.junit)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cases = load_jsonl(args.cases)
    if args.model == "fake":
        model: ScriptedModel | OpenAICompatibleModel = sample_model()
    else:
        if not args.base_url:
            print("error: --base-url is required with --model http", file=sys.stderr)
            return 2
        model = OpenAICompatibleModel(
            base_url=args.base_url,
            model=args.model_name,
            api_key_env=args.api_key_env,
            price_per_1k_tokens_usd=args.price_per_1k,
        )
    run = run_cases(cases, model, run_name=args.name)
    _print_summary(run)
    _write_reports(run, args.json, args.html, args.junit)
    return 0 if run.failed_count == 0 else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = load_run_file(args.baseline)
    candidate = load_run_file(args.candidate)
    comparison = compare_runs(baseline, candidate)
    print(f"Baseline '{comparison.baseline_name}': {comparison.baseline_pass_rate:.0%} pass")
    print(f"Candidate '{comparison.candidate_name}': {comparison.candidate_pass_rate:.0%} pass")
    print(f"Pass-rate delta: {comparison.pass_rate_delta:+.0%}")
    print(f"Improved: {', '.join(comparison.improved) or '-'}")
    print(f"Regressed: {', '.join(comparison.regressed) or '-'}")
    if comparison.only_in_baseline or comparison.only_in_candidate:
        print(f"Only in baseline: {', '.join(comparison.only_in_baseline) or '-'}")
        print(f"Only in candidate: {', '.join(comparison.only_in_candidate) or '-'}")
    if args.json:
        Path(args.json).write_text(comparison_to_json(comparison) + "\n", encoding="utf-8")
        print(f"Wrote comparison JSON: {args.json}")
    return 1 if comparison.has_regressions else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-eval", description="LLM evaluation harness")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the built-in sample dataset offline")
    demo.add_argument("--json", help="write JSON report to this path")
    demo.add_argument("--html", help="write HTML report to this path")
    demo.add_argument("--junit", help="write JUnit XML report to this path (for CI)")
    demo.set_defaults(func=_cmd_demo)

    run = sub.add_parser("run", help="run a JSONL dataset")
    run.add_argument("cases", help="path to a .jsonl dataset")
    run.add_argument("--name", default="run", help="run name recorded in the report")
    run.add_argument("--model", choices=["fake", "http"], default="fake",
                     help="'fake' = deterministic offline sample model; 'http' = OpenAI-compatible endpoint")
    run.add_argument("--base-url", help="base URL for --model http, e.g. https://api.example.com/v1")
    run.add_argument("--model-name", default="gpt-4o-mini", help="model name for --model http")
    run.add_argument("--api-key-env", default="LLM_EVAL_API_KEY",
                     help="env var holding the API key for --model http")
    run.add_argument("--price-per-1k", type=float, default=0.0,
                     help="flat USD per 1k tokens for cost estimates (--model http)")
    run.add_argument("--json", help="write JSON report to this path")
    run.add_argument("--html", help="write HTML report to this path")
    run.add_argument("--junit", help="write JUnit XML report to this path (for CI)")
    run.set_defaults(func=_cmd_run)

    compare = sub.add_parser("compare", help="compare two JSON run reports for regressions")
    compare.add_argument("baseline", help="baseline run report (.json)")
    compare.add_argument("candidate", help="candidate run report (.json)")
    compare.add_argument("--json", help="write comparison JSON to this path")
    compare.set_defaults(func=_cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
