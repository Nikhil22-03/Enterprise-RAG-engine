"""Score answers with Ragas. Saves after every step, so a run can span days.

    python -m evaluation.run_ragas --out evaluation/results/full.json

Groq's free plan allows 100 requests a day per model. When that limit is hit, run
the same command again later and it continues where it stopped. Limits per minute
are waited out.
"""

import argparse
import hashlib
import json
import math
import os
import sqlite3
from importlib.metadata import version
from pathlib import Path
from time import sleep

from groq import APIStatusError, RateLimitError
from langchain_core.rate_limiters import InMemoryRateLimiter

from answering import build_answerer
from evaluation.evidence import ROOT, load_questions
from evaluation.scores import Summary, fill_failed, is_failed, summarise
from models import ANSWER_MODEL, JUDGE_MODEL, make_answer_llm, make_judge_llm
from retrieval import INDEX_PATH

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

ANSWER_FILES = ("answering.py", "retrieval.py", "models.py", "prompts.yaml")
FAILED = "failed"  # NaN is not valid JSON

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # Ragas sends usage data by default

# Groq's free plan can also limit the judge to 1,000 output tokens a minute.
SECONDS_BETWEEN_JUDGE_REQUESTS = 15
LIMIT_WAITS = (65, 65, 130)  # seconds to wait when a limit per minute is hit anyway


class LimitReached(RuntimeError):
    pass


def wait_out_minute_limits(call):
    """Runs call(). Waits when a limit per minute is hit; a limit per day ends the run."""
    for wait in (*LIMIT_WAITS, None):
        try:
            return call()
        except RateLimitError as error:
            if wait is None or "per day" in str(error):
                raise LimitReached(str(error)) from error
            print(f"Groq's limit per minute was hit; waiting {wait} seconds", flush=True)
            sleep(wait)


def is_setup_error(error: Exception) -> bool:
    """A wrong key or a retired model fails every score, so stop instead of recording failures."""
    if not isinstance(error, APIStatusError):
        return False
    details = error.body.get("error", {}) if isinstance(error.body, dict) else {}
    return error.status_code in (401, 403, 404) or details.get("code") == "model_decommissioned"


def indexed_texts() -> list[str]:
    """The chunk texts in the index the app searches, read without opening it in Chroma."""
    db = (ROOT / INDEX_PATH / "chroma.sqlite3").as_uri() + "?mode=ro&immutable=1"
    connection = sqlite3.connect(db, uri=True)
    try:
        rows = connection.execute("SELECT string_value FROM embedding_metadata WHERE key = 'chroma:document'")
        return sorted(text for (text,) in rows)
    finally:
        connection.close()


def current_version(questions: list[dict]) -> dict:
    """Identifies everything that can change an answer or a score."""
    digest = hashlib.sha256()
    for name in ANSWER_FILES:
        digest.update((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    for text in (CORRECTNESS_PROMPT, *indexed_texts()):
        digest.update(text.encode())
    return {"answer_model": ANSWER_MODEL, "judge_model": JUDGE_MODEL, "ragas": version("ragas"),
            "code_and_index": digest.hexdigest()[:12], "question_ids": [q["id"] for q in questions]}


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
        partial = path.with_name(path.name + ".partial")  # so an interrupted write cannot damage the saved run
        partial.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(partial, path)


def cites_labelled_page(question: dict, citations: list[str]) -> bool:
    return any(f"{e['source']} (Page {e['page']})" in citations for e in question["evidence"])


def add_answers(run: dict, questions: list[dict], answerer, path: Path | None) -> None:
    for q in questions:
        saved = run["rows"].get(str(q["id"]))
        if saved and (saved["question"], saved["reference"]) == (q["question"], q["reference"]):
            saved["cited_labelled_page"] = cites_labelled_page(q, saved["citations"])  # labels may have changed
            continue
        reply = wait_out_minute_limits(lambda: answerer.reply(q["question"], []))
        run["rows"][str(q["id"])] = {
            "question": q["question"], "reference": q["reference"], "answer": reply.answer,
            "citations": reply.citations, "cited_labelled_page": cites_labelled_page(q, reply.citations), "refused": reply.refused,
            "contexts": [d.page_content for d in reply.documents], "scores": {},
        }
        save_run(path, run)


def add_scores(run: dict, judge, path: Path | None) -> None:
    """judge(metric, row) returns a score or NaN. Each failure gets one retry, before the next metric starts."""
    for metric in METRICS:
        for attempt in ("scores", "retry_scores"):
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

    # current_version() does not cover the metric settings below: use a new file if you change them.
    llm = make_judge_llm()
    llm.rate_limiter = InMemoryRateLimiter(requests_per_second=1 / SECONDS_BETWEEN_JUDGE_REQUESTS, max_bucket_size=1)
    metrics = {"faithfulness": Faithfulness(), "answer_relevancy": AnswerRelevancy(strictness=1)}

    def correctness(row: dict) -> float:
        verdict = llm.invoke(CORRECTNESS_PROMPT.format(**row)).content.strip().strip(".*").upper()
        return {"CORRECT": 1.0, "INCORRECT": 0.0}.get(verdict, math.nan)

    def ragas_score(metric: str, row: dict) -> float:
        data = {"question": [row["question"]], "answer": [row["answer"]],
                "contexts": [row["contexts"]], "ground_truth": [row["reference"]]}
        result = evaluate(
            Dataset.from_dict(data), metrics=[metrics[metric]], llm=llm, embeddings=embeddings,
            raise_exceptions=True, show_progress=False,
            # One attempt, because wait_out_minute_limits does the waiting. The long timeout leaves
            # room for spaced requests; hitting it would record a missing score.
            run_config=RunConfig(max_workers=1, max_retries=1, timeout=600),
        )
        return result[metric][0]

    def judge(metric: str, row: dict) -> float:
        try:
            return wait_out_minute_limits(
                lambda: correctness(row) if metric == "correctness" else ragas_score(metric, row))
        except LimitReached:
            raise
        except Exception as error:
            if is_setup_error(error):
                raise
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


def evaluation_answerer(state):
    """The app's answerer without the fallback model, which would mix two models' answers.

    It waits out Groq's per-minute limit, which the app does not do.
    """
    return build_answerer(make_answer_llm(max_retries=5), state.retriever, state.prompts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ci-gate", action="store_true", help="Use the 20 CI questions instead of all 40.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app):
        try:
            run = run_benchmark(load_questions(args.ci_gate), evaluation_answerer(app.state), app.state.embedding_function, args.out)
        except LimitReached as error:
            raise SystemExit(f"Groq limit reached; progress is saved in {args.out}. Run again later.\n{error}")
    print(report(run))


if __name__ == "__main__":
    main()
