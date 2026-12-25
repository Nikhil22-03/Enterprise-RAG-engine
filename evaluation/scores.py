"""Summarise judge scores without hiding the ones that failed.

Ragas returns NaN when the judge's reply could not be used. A plain mean skips
those silently. Here they are counted, and too many of them in a gated metric fail the run.
"""

import math
from dataclasses import dataclass

MAX_FAILED_SHARE = 0.05


@dataclass(frozen=True)
class Summary:
    metric: str
    mean: float  # over the scores that worked; NaN if none did
    failed: int
    total: int

    def __str__(self) -> str:
        return f"{self.metric}: {self.mean:.4f} over {self.total - self.failed} of {self.total} ({self.failed} failed)"


def is_failed(score) -> bool:
    return score is None or math.isnan(score)


def fill_failed(first: list, retry_scores: dict[int, float]) -> list:
    """Replace only failed scores, by row number. Scores that worked never change."""
    return [retry_scores.get(i, s) if is_failed(s) else s for i, s in enumerate(first)]


def summarise(metric: str, scores: list) -> Summary:
    valid = [s for s in scores if not is_failed(s)]
    mean = sum(valid) / len(valid) if valid else math.nan
    return Summary(metric, mean, failed=len(scores) - len(valid), total=len(scores))


def gate_problems(summaries: list[Summary], thresholds: dict[str, float]) -> list[str]:
    """Reasons to fail the run; empty means it passed. Metrics without a threshold are only reported."""
    by_metric = {s.metric: s for s in summaries}
    problems = [f"{metric} was not measured" for metric in thresholds if metric not in by_metric]
    for s in summaries:
        if s.metric not in thresholds:
            continue
        if not s.mean >= thresholds[s.metric]:
            problems.append(f"{s} is below {thresholds[s.metric]}")
        if s.total == 0 or s.failed / s.total > MAX_FAILED_SHARE:
            problems.append(f"{s.metric}: {s.failed} of {s.total} scores failed; the limit is {MAX_FAILED_SHARE:.0%}")
    return problems
