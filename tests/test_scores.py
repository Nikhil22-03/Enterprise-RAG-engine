import math

from evaluation.scores import fill_failed, gate_problems, summarise

NAN = math.nan


def test_failed_scores_are_counted_and_left_out_of_the_mean():
    s = summarise("faithfulness", [1.0, NAN, 0.5, None])
    assert (s.mean, s.failed, s.total) == (0.75, 2, 4)
    assert "over 2 of 4 (2 failed)" in str(s)


def test_retry_only_replaces_failed_scores():
    assert fill_failed([0.4, NAN, 0.9], {0: 1.0, 1: 0.8}) == [0.4, 0.8, 0.9]


def test_a_retry_that_fails_again_stays_failed():
    assert summarise("m", fill_failed([NAN], {0: NAN})).failed == 1


LIMITS = {"a": 0.85, "b": 0.85}


def test_gate_applies_the_five_percent_limit_to_each_metric():
    good = [1.0] * 20
    assert gate_problems([summarise("a", good[:-1] + [NAN]), summarise("b", good[:-1] + [NAN])], LIMITS) == []
    assert gate_problems([summarise("a", good[:-2] + [NAN] * 2), summarise("b", good)], LIMITS)
    assert gate_problems([summarise("a", good), summarise("b", good[:-2] + [NAN] * 2)], LIMITS)


def test_gate_fails_on_a_low_mean_or_a_metric_with_no_scores():
    good = summarise("b", [1.0] * 20)
    assert gate_problems([summarise("a", [0.8] * 20), good], LIMITS)
    assert gate_problems([summarise("a", [NAN] * 20), good], LIMITS)
    assert gate_problems([], LIMITS)


def test_a_metric_without_a_threshold_is_reported_but_not_gated():
    scores = [summarise("a", [1.0]), summarise("b", [1.0]), summarise("c", [0.1, NAN])]
    assert gate_problems(scores, LIMITS) == []
