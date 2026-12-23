"""llm-eval-harness: dataset-driven LLM evaluation with pluggable scorers,
regression comparison, and JSON/HTML reports. Runs offline by default."""

from .compare import Comparison, compare_runs
from .dataset import load_jsonl, parse_jsonl
from .engine import run_cases
from .models import OpenAICompatibleModel, ScriptedModel
from .report import load_run_file, run_to_html, run_to_json, run_to_junit_xml
from .scorers import register_scorer, score
from .stats import ConfidenceInterval, PairedComparison, bootstrap_ci, paired_comparison, pass_rate_ci
from .types import CaseResult, EvalCase, ModelResponse, RunResult, ScorerResult

__version__ = "0.1.0"

__all__ = [
    "CaseResult",
    "ConfidenceInterval",
    "Comparison",
    "EvalCase",
    "ModelResponse",
    "OpenAICompatibleModel",
    "PairedComparison",
    "RunResult",
    "ScorerResult",
    "ScriptedModel",
    "bootstrap_ci",
    "compare_runs",
    "load_jsonl",
    "load_run_file",
    "paired_comparison",
    "parse_jsonl",
    "pass_rate_ci",
    "register_scorer",
    "run_cases",
    "run_to_html",
    "run_to_json",
    "run_to_junit_xml",
    "score",
]
