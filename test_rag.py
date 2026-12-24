"""The Ragas regression gate: 20 of the 40 benchmark questions, to keep CI fast.

Makes about 80 Groq calls, so it is not part of the default `pytest` run.
"""

from fastapi.testclient import TestClient

from evaluation.evidence import load_questions
from evaluation.run_ragas import report, run_benchmark, summaries
from evaluation.scores import gate_problems
from main import app

THRESHOLD = 0.85


def test_rag_regression_gate():
    with TestClient(app):
        run = run_benchmark(load_questions(ci_gate_only=True), app.state.answerer, app.state.embedding_function)
    print("\n" + report(run))
    problems = gate_problems(summaries(run), THRESHOLD)
    assert not problems, "; ".join(problems)
