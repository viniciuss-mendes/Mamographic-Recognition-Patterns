import numpy as np
import pytest

from mammodensity.uncertainty import (
    calibration,
    conformal_report,
    conformal_threshold,
    plausible,
    thresholds,
)


def test_threshold_keeps_the_promised_share():
    scores = np.arange(1, 100) / 100
    threshold = conformal_threshold(scores)
    assert threshold == 0.1
    assert (scores >= threshold).mean() >= 0.9


def test_too_few_cases_rule_nothing_out():
    assert conformal_threshold(np.array([0.9, 0.8])) == 0


def test_the_most_likely_class_is_always_plausible():
    assert plausible(np.array([0.3, 0.25, 0.25, 0.2]), 0.5).tolist() == [True, False, False, False]
    assert plausible(np.array([0.5, 0.4, 0.1, 0.0]), 0.2).tolist() == [True, True, False, False]


@pytest.fixture(scope="module")
def honest():
    """Answers for 500 exams whose probabilities are the true ones."""
    rng = np.random.default_rng(0)
    exams = np.repeat([f"{e:03d}" for e in range(500)], 4)
    chances = rng.dirichlet([0.7] * 4, 500)
    labels = np.array([rng.choice(4, p=p) for p in chances]) + 1
    return np.repeat(chances, 4, axis=0), np.repeat(labels, 4), exams


@pytest.mark.parametrize("views", [1, 4])
def test_sets_hold_the_right_class_as_often_as_promised(honest, views):
    probabilities, labels, exams = honest
    report = conformal_report(probabilities[None], labels, exams, views)
    assert report["coverage"] == pytest.approx(0.9, abs=0.02)
    assert sum(report["sizes"]) == pytest.approx(1)


def test_one_threshold_for_each_number_of_views(honest):
    assert list(thresholds(*honest)) == ["1", "2", "3", "4"]


def test_calibration_tells_honest_answers_from_boastful_ones(honest):
    probabilities, labels, _ = honest
    boastful = probabilities**4 / (probabilities**4).sum(axis=1, keepdims=True)
    assert calibration(probabilities, labels)["expectedError"] < 0.06
    assert calibration(boastful, labels)["expectedError"] > 0.12
