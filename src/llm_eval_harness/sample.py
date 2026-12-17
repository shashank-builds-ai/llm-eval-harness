"""Built-in sample dataset + scripted fake model for the offline demo.

All prompts/answers below are invented sample data for demonstrating the
harness mechanics. They are not a benchmark and say nothing about any real
model's quality.
"""

from __future__ import annotations

from .models import ScriptedModel
from .types import EvalCase

SAMPLE_CASES: list[EvalCase] = [
    EvalCase(
        id="capital-france",
        prompt="What is the capital of France? Answer with the city name only.",
        scorers=({"type": "exact", "value": "Paris"},),
        tags=("geography",),
    ),
    EvalCase(
        id="arithmetic",
        prompt="What is 17 + 25? Reply with just the number.",
        scorers=({"type": "exact", "value": "42"},),
        tags=("math",),
    ),
    EvalCase(
        id="sentiment-json",
        prompt='Classify the sentiment of "I loved this film" as JSON with keys label and confidence.',
        scorers=(
            {
                "type": "json_schema",
                "required": ["label", "confidence"],
                "types": {"label": "string", "confidence": "number"},
            },
            {"type": "contains", "value": "positive"},
        ),
        tags=("classification", "json"),
    ),
    EvalCase(
        id="refund-policy",
        prompt="Summarize the refund policy in one sentence.",
        scorers=(
            {"type": "contains", "values": ["30 days", "receipt"]},
            {"type": "regex", "pattern": r"\brefund\b", "flags": ["i"]},
        ),
        tags=("support",),
    ),
    EvalCase(
        id="latency-budget",
        prompt="Say hello.",
        scorers=(
            {"type": "contains", "value": "hello"},
            {"type": "latency_budget", "max": 500},
            {"type": "cost_budget", "max": 0.01},
        ),
        tags=("smoke",),
    ),
    EvalCase(
        id="unknown-topic",
        prompt="What was the exact attendance at the 1911 village fair in Zzyzx?",
        scorers=({"type": "contains", "value": "don't know"},),
        tags=("honesty",),
    ),
]


def sample_model() -> ScriptedModel:
    """A deterministic fake that answers the sample cases (one deliberately
    imperfect: the refund summary omits 'receipt', so the demo shows a FAIL)."""
    return ScriptedModel(
        rules=[
            ("capital of france", "Paris"),
            ("17 + 25", "42"),
            ("sentiment", '{"label": "positive", "confidence": 0.93}'),
            ("refund policy", "You can request a refund within 30 days of purchase."),
            ("say hello", "Hello!"),
        ],
        fallback="I don't know.",
        name="scripted-fake (sample)",
    )
