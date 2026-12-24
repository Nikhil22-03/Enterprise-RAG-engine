"""Score answers with Ragas. Saves after every step, so a run can span days.

    python -m evaluation.run_ragas --out evaluation/results/full.json

Groq's free plan allows 100 requests a day per model. When a limit is hit, run
the same command again later and it continues where it stopped.
"""

import argparse
import hashlib
import json
import math
import os
from importlib.metadata import version
from pathlib import Path

from groq import AuthenticationError, NotFoundError, PermissionDeniedError, RateLimitError

from evaluation.evidence import ROOT, load_questions
from evaluation.scores import Summary, fill_failed, is_failed, summarise
from models import ANSWER_MODEL, JUDGE_MODEL, make_judge_llm

# Ragas checks the answer against the retrieved text and the question, never the
# reference, so a confident answer from the wrong passage can score well on both.
# "correctness" asks the judge whether the answer agrees with the reference.
METRICS = ("faithfulness", "answer_relevancy", "correctness")
CORRECTNESS_PROMPT = """Compare an answer with the reference answer to the same question.

Question: {question}
Reference: {reference}
Answer: {answer}

The answer is correct if it states the main fact of the reference and contradicts none of it.
Extra detail and different wording are fine. Reply with one word: CORRECT or INCORRECT."""

# A wrong key or model name would fail every score, so stop instead of recording failures.
SETUP_ERRORS = (AuthenticationError, NotFoundError, PermissionDeniedError)
ANSWER_FILES = ("answering.py", "retrieval.py", "models.py", "prompts.yaml", "evaluation/questions.json",
                "evaluation/run_ragas.py")
FAILED = "failed"  # NaN is not valid JSON


class LimitReached(RuntimeError):
    pass


def current_version(questions: list[dict]) -> dict:
    """Identifies everything that can change an answer or a score."""
    digest = hashlib.sha256()
    for name in ANSWER_FILES:
        digest.update((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    for pdf in sorted((ROOT / "data").glob("*.pdf")):
        digest.update(pdf.read_bytes())
    return {"answer_model": ANSWER_MODEL, "judge_model": JUDGE_MODEL, "ragas": version("ragas"),
            "code_and_documents": digest.hexdigest()[:12], "question_ids": [q["id"] for q in questions]}


def load_run(path: Path | None, run_version: dict) -> dict:
    if path is None or not path.exists():
        return {"version": run_version, "rows": {}}
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["version"] != run_version:
        raise SystemExit(f"{path} was made with {run['version']}, not {run_version}. Use a new file.")
    return run


def save_run(path: Path | None, run: dict) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")  # so an interrupted write cannot damage the saved run
        partial.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(partial, path)


def cites_labelled_page(question: dict, citations: list[str]) -> bool:
    return any(f"{e['source']} (Page {e['page']})" in citations for e in question["evidence"])


def add_answers(run: dict, questions: list[dict], answerer, path: Path | None) -> None:
    for q in questions:
        if str(q["id"]) in run["rows"]:
            continue
        try:
            reply = answerer.reply(q["question"], [])
        except RateLimitError as error:
            raise LimitReached(str(error)) from error
        run["rows"][str(q["id"])] = {
            "question": q["question"], "reference": q["reference"], "answer": reply.answer,
            "citations": reply.citations, "cited_labelled_page": cites_labelled_page(q, reply.citations), "refused": reply.refused,
            "contexts": [d.page_content for d in reply.documents], "scores": {},
        }
        save_run(path, run)


def add_scores(run: dict, judge, path: Path | None) -> None:
    """judge(metric, row) returns a score or NaN. Each failure gets one retry."""
    for attempt in ("scores", "retry_scores"):
        for metric in METRICS:
            for row in run["rows"].values():
                if attempt == "retry_scores" and row["scores"][metric] != FAILED:
                    continue
                done = row.setdefault(attempt, {})
                if metric in done:
                    continue
                # Every benchmark question can be answered, so refusing is a wrong answer.
                score = 0.0 if row["refused"] else judge(metric, row)
                done[metric] = FAILED if is_failed(score) else float(score)
                save_run(path, run)


def summaries(run: dict) -> list[Summary]:
    def number(score):
        return math.nan if score in (FAILED, None) else score

    rows = list(run["rows"].values())
    result = []
    for metric in METRICS:
        first = [number(r["scores"].get(metric)) for r in rows]
        retry = {i: number(r.get("retry_scores", {}).get(metric)) for i, r in enumerate(rows)}
        result.append(summarise(metric, fill_failed(first, retry)))
    return result


def make_judge(embeddings):
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import AnswerRelevancy, Faithfulness
    from ragas.run_config import RunConfig

    llm = make_judge_llm()
    metrics = {"faithfulness": Faithfulness(), "answer_relevancy": AnswerRelevancy(strictness=1)}

    def correctness(row: dict) -> float:
        verdict = llm.invoke(CORRECTNESS_PROMPT.format(**row)).content.strip().strip(".*").upper()
        return {"CORRECT": 1.0, "INCORRECT": 0.0}.get(verdict, math.nan)

    def ragas_score(metric: str, row: dict) -> float:
        data = {"question": [row["question"]], "answer": [row["answer"]],
                "contexts": [row["contexts"]], "ground_truth": [row["reference"]]}
        result = evaluate(
            Dataset.from_dict(data), metrics=[metrics[metric]], llm=llm, embeddings=embeddings,
            raise_exceptions=True, show_progress=False, run_config=RunConfig(max_workers=1, max_retries=3),
        )
        return result[metric][0]

    def judge(metric: str, row: dict) -> float:
        try:
            return correctness(row) if metric == "correctness" else ragas_score(metric, row)
        except SETUP_ERRORS:
            raise
        except RateLimitError as error:
            raise LimitReached(str(error)) from error
        except Exception as error:
            print(f"Judge failed on {metric}: {type(error).__name__}", flush=True)
            return math.nan

    return judge


def run_benchmark(questions: list[dict], answerer, embeddings, path: Path | None = None) -> dict:
    run = load_run(path, current_version(questions))
    add_answers(run, questions, answerer, path)
    add_scores(run, make_judge(embeddings), path)
    return run


def report(run: dict) -> str:
    rows = run["rows"].values()
    cited = sum(r["cited_labelled_page"] for r in rows)
    refused = sum(r["refused"] for r in rows)
    return "\n".join([*map(str, summaries(run)), f"cited a labelled page: {cited} of {len(rows)}",
                      f"refused: {refused} of {len(rows)} (scored 0)"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ci-gate", action="store_true", help="Use the 20 CI questions instead of all 40.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app):
        try:
            run = run_benchmark(load_questions(args.ci_gate), app.state.answerer, app.state.embedding_function, args.out)
        except LimitReached as error:
            raise SystemExit(f"Groq limit reached; progress is saved in {args.out}. Run again later.\n{error}")
    print(report(run))


if __name__ == "__main__":
    main()
