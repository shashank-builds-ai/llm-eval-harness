"""llm-eval-harness: dataset-driven LLM evaluation with pluggable scorers,
regression comparison, and JSON/HTML reports. Runs offline by default."""

from .compare import Comparison, compare_runs
from .dataset import load_jsonl, parse_jsonl
from .engine import run_cases
from .models import OpenAICompatibleModel, ScriptedModel
from .report import load_run_file, run_to_html, run_to_json
from .scorers import register_scorer, score
from .types import CaseResult, EvalCase, ModelResponse, RunResult, ScorerResult

__version__ = "0.1.0"

__all__ = [
    "CaseResult",
    "Comparison",
    "EvalCase",
    "ModelResponse",
    "OpenAICompatibleModel",
    "RunResult",
    "ScorerResult",
    "ScriptedModel",
    "compare_runs",
    "load_jsonl",
    "load_run_file",
    "parse_jsonl",
    "register_scorer",
    "run_cases",
    "run_to_html",
    "run_to_json",
    "score",
]
