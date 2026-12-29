# LLM Eval Harness

A small, dependency-free Python harness for evaluating LLM outputs against a
dataset of test cases — with pluggable scorers, regression comparison between
runs, and JSON/HTML/JUnit XML reports. It runs **fully offline** with a deterministic
fake model, so demos and tests need no API keys.

Built from scratch by [Shashank Narayandas](https://github.com/shashank-builds-ai).

> **Honesty note:** the bundled dataset and fake model are invented sample
> data for demonstrating the mechanics. The demo pass rate says nothing about
> any real model's quality, and the fake model's latency/cost figures are
> fixed synthetic values, not measurements.

## Why

Prompt or model changes silently break things. This harness turns "does it
still work?" into a repeatable check: define cases once in JSONL, score every
response the same way, and diff two runs to see exactly which cases flipped.

## Architecture

```
JSONL dataset ──► dataset.py ──► engine.py ──► RunResult ──► report.py (JSON / HTML)
                                     │              │
                              models.py        compare.py ──► regression diff
                         (fake / HTTP adapter)      ▲
                                     │              │
                                 scorers.py    baseline + candidate reports
                         (exact · contains · regex · json_schema ·
                          latency/cost budget · custom callable)
```

- **`types.py`** — `EvalCase`, `ModelResponse`, `ScorerResult`, `CaseResult`, `RunResult`.
- **`dataset.py`** — JSONL loading with line-numbered errors and duplicate-id checks.
- **`scorers.py`** — pluggable scoring; a case passes only if *all* its scorers pass.
- **`models.py`** — `ScriptedModel` (deterministic offline fake) and
  `OpenAICompatibleModel` (optional, env-keyed, injectable transport).
- **`engine.py`** — run orchestration; model errors are captured per case,
  and cases with no scorers fail closed instead of inflating the pass rate.
- **`compare.py`** — pass-rate delta, per-case improved/regressed flips,
  latency/cost deltas.
- **`stats.py`** — percentile bootstrap confidence intervals for aggregate
  scores and paired candidate-vs-baseline comparison (mean difference, CI,
  win/loss/tie rates), deterministic for a fixed seed.
- **`report.py`** — JSON round-trip, a self-contained HTML report
  (all model output HTML-escaped), and JUnit XML for CI reporters.
- **`cli.py`** — `llm-eval demo | run | compare`, CI-friendly exit codes
  (`run` exits 1 on any failure, `compare` exits 1 on any regression).

## Quickstart

No dependencies; Python 3.10+.

```bash
git clone https://github.com/shashank-builds-ai/llm-eval-harness.git
cd llm-eval-harness
pip install -e .          # or just use PYTHONPATH=src

llm-eval demo                                   # offline sample run
llm-eval demo --json reports/base.json --html reports/base.html --junit reports/base.xml
llm-eval run examples/cases.jsonl --name candidate --json reports/cand.json
llm-eval compare reports/base.json reports/cand.json
```

### Demo output (verified)

```
Run 'demo' on model 'scripted-fake (sample)': 5/6 passed (83%), mean latency 12 ms, total cost $0.0006
  [PASS] capital-france
  [PASS] arithmetic
  [PASS] sentiment-json
  [FAIL] refund-policy
         contains: missing substring(s): ['receipt']
  [PASS] latency-budget
  [PASS] unknown-topic
```

The refund case fails on purpose — the sample fake's summary omits the word
"receipt" — so the failure path and scorer detail are visible in the demo.

## Writing cases

One JSON object per line (`#` comments and blank lines are allowed):

```json
{"id": "capital-france", "prompt": "What is the capital of France? Answer with the city name only.", "scorers": [{"type": "exact", "value": "Paris"}], "tags": ["geography"]}
{"id": "sentiment-json", "prompt": "Classify sentiment as JSON with label and confidence.", "scorers": [{"type": "json_schema", "required": ["label", "confidence"], "types": {"label": "string", "confidence": "number"}}]}
```

### Scorers

| Type | Spec | Passes when |
| --- | --- | --- |
| `exact` | `{"value": "Paris", "case_sensitive": false}` | normalized response equals value |
| `contains` | `{"values": ["30 days", "receipt"], "mode": "all"}` | substrings present (`all`/`any`) |
| `regex` | `{"pattern": "\\brefund\\b", "flags": ["i"]}` | pattern searches successfully |
| `json_schema` | `{"required": [...], "types": {"k": "string"}}` | response is a JSON object with required keys of the given simple types |
| `latency_budget` | `{"max": 500}` | response latency ≤ max ms |
| `cost_budget` | `{"max": 0.01}` | response cost ≤ max USD |
| `callable` | `{"name": "my_scorer"}` | a Python function registered via `register_scorer` returns truthy |

```python
from llm_eval_harness import register_scorer, run_cases, load_jsonl, ScriptedModel

register_scorer("polite", lambda r, case, spec: "please" in r.text.lower())
cases = load_jsonl("examples/cases.jsonl")
run = run_cases(cases, ScriptedModel(rules=[("capital of france", "Paris")]))
print(run.summary())
```

## Evaluating a real model (optional)

Any OpenAI-compatible `/chat/completions` endpoint works. The key is read
from an environment variable at call time and never written to reports:

```bash
export LLM_EVAL_API_KEY="..."   # your key; never commit it
llm-eval run examples/cases.jsonl --model http \
  --base-url https://api.example.com/v1 \
  --model-name your-model \
  --price-per-1k 0.002 \
  --json reports/real.json --html reports/real.html
```

The HTTP adapter is covered by mock-transport unit tests only; no live vendor
API was called while building this project.

## Uncertainty: bootstrap confidence intervals

A pass rate from a small dataset is a point estimate, not a fact — 8/10 and
80/100 both read as 80%, but they support very different conclusions.
`stats.py` attaches percentile bootstrap intervals (2,000 resamples by
default, deterministic for a given `seed`) to aggregate scores, and compares
two runs *paired* over their shared cases so case difficulty cancels out:

```python
from llm_eval_harness import bootstrap_ci, paired_comparison, pass_rate_ci

ci = pass_rate_ci(run, seed=1)                 # CI for one run's pass rate
print(ci.estimate, ci.lower, ci.upper)         # e.g. 0.8, 0.5, 1.0 at n=10

result = paired_comparison(baseline, candidate, seed=1)
print(result.mean_diff, result.diff_ci)        # candidate - baseline, with CI
print(result.win_rate, result.significant)     # share of cases flipped to pass;
                                               # True when the CI excludes 0
```

`bootstrap_ci(values)` works on any per-case numeric score (latencies, costs,
graded scores), not just pass/fail. Intervals are percentile bootstrap, so
treat them as a noise gauge for small datasets rather than an exact
significance test.

## CI integration: JUnit XML

`--junit` (on `demo` and `run`) writes the run as JUnit XML, the
format Jenkins/GitLab/Azure DevOps/GitHub test reporters already
consume — so eval cases show up next to unit tests, with history and
flakiness tracking, instead of only in a log. Mapping: one
`<testcase>` per case (`classname` from its tags, `time` from
latency), a `<failure>` when scorers fail (message = first failing
scorer; body = every failing scorer plus prompt and response), and
an `<error>` when the model itself raised — CI distinguishes "the
model broke" from "the answer was wrong". Suite `<properties>` carry
model, pass rate, and total cost. Model output is escaped and
stripped of XML-forbidden control characters, so a stray `\x00` in a
response cannot make the whole report unparseable.

```bash
llm-eval run examples/cases.jsonl --name candidate --junit reports/cand.xml
# exit code is still 1 on any failure; the XML is written either way
```

```python
from llm_eval_harness import run_to_junit_xml

xml = run_to_junit_xml(run)                 # suite name defaults to the run name
xml = run_to_junit_xml(run, suite_name="ci/evals")
```

## Tests

82 tests (scorers, dataset parsing, engine, comparison flips, bootstrap
intervals and paired comparison, mock HTTP adapter, report
escaping/round-trip, JUnit XML mapping/escaping/CLI export, CLI exit codes):

```bash
python -m pytest -q                 # with dev extras installed
PYTHONPATH=src python -m unittest discover -s tests   # zero-install option
```

## Docker

```bash
docker build -t llm-eval-harness .
docker run --rm llm-eval-harness demo
```

(The Dockerfile is provided for convenience; it was not build-verified in the
environment where this project was authored.)

## Limitations

- `json_schema` is intentionally *schema-ish* (required keys + simple types),
  not full JSON Schema — no nesting rules, enums, or numeric ranges.
- No LLM-as-judge scorer yet; custom callables are the extension point.
- Runs are sequential and single-process; no concurrency, retries, or caching.
- Cost figures for HTTP models are a flat per-1k-token estimate you supply,
  not provider billing data.
- The sample dataset demonstrates mechanics only — it is not a benchmark.

## License

MIT © 2026 Shashank Narayandas
