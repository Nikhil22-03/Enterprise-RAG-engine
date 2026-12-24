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


def test_gate_passes_at_five_percent_failed_and_fails_above_it():
    good = [1.0] * 20
    assert gate_problems([summarise("a", good[:-1] + [NAN]), summarise("b", good[:-1] + [NAN])], 0.85) == []
    assert gate_problems([summarise("a", good[:-3] + [NAN] * 3), summarise("b", good)], 0.85)


def test_gate_fails_on_a_low_mean_or_when_every_score_failed():
    assert gate_problems([summarise("a", [0.8] * 20)], 0.85)
    assert gate_problems([summarise("a", [NAN] * 20)], 0.85)
    assert gate_problems([], 0.85)
