"""The Ragas regression gate: 20 of the 40 benchmark questions, to save Groq quota.

Makes about 100 Groq calls, so it is not part of the default `pytest` run.
"""

import json

from fastapi.testclient import TestClient

from evaluation.evidence import load_questions
from evaluation.run_ragas import LimitReached, evaluation_answerer, report, run_benchmark, summaries
from evaluation.scores import gate_problems
from main import app

THRESHOLDS = {"faithfulness": 0.85, "answer_relevancy": 0.85}  # correctness is reported, not gated yet


def test_rag_regression_gate(tmp_path):
    path = tmp_path / "run.json"
    with TestClient(app):
        try:
            run = run_benchmark(
                load_questions(ci_gate_only=True), evaluation_answerer(app.state), app.state.embedding_function, path
            )
        except LimitReached as error:
            if not path.exists():  # stopped before the first answer
                raise
            # Correctness is scored last and is not gated, so a limit there must not fail the gate.
            # Missing faithfulness or relevancy scores still do.
            print(f"\nStopped early: {error}")
            run = json.loads(path.read_text(encoding="utf-8"))
    print("\n" + report(run))
    problems = gate_problems(summaries(run), THRESHOLDS)
    assert not problems, "; ".join(problems)
