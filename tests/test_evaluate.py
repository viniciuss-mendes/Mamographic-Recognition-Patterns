import json

import numpy as np
import pytest

from conftest import ROOT
from mammodensity import legacy
from mammodensity.evaluate import (
    CrossValidation,
    bootstrap_interval,
    cross_validate,
    summarise,
    summarise_exams,
)

REPORT = json.loads((ROOT / "web" / "data" / "evaluation.json").read_text("utf-8"))


class Spy:
    """Always answers II, and keeps what it was trained and tested with."""

    def __init__(self, exams):
        self.trained = set(exams)
        self.tested = []

    def predict(self, x):
        self.tested.append(x)
        return np.full(len(x), 2)


@pytest.mark.parametrize("grouped", [True, False])
def test_exams_are_split_only_when_asked(data, grouped):
    spies = []

    def fit(x, y, exams):
        spies.append(Spy(exams))
        return spies[-1]

    x = data.features
    cross_validate(x, data.labels, data.exams, fit, 2, [x], grouped=grouped)
    exam_of = {row.tobytes(): e for e, row in zip(data.exams, x, strict=True)}
    leaks = [len(spy.trained & {exam_of[r.tobytes()] for r in spy.tested[0]}) for spy in spies]
    assert len(leaks) == 10
    assert all(n == 0 for n in leaks) if grouped else all(n > 0 for n in leaks)


def test_every_patch_is_answered_once_per_repeat(data):
    x = data.features
    [cv] = cross_validate(x, data.labels, data.exams, lambda x, y, exams: Spy(exams), 3, [x])
    assert cv.predicted.shape == (3, 400) and (cv.predicted == 2).all()
    metrics = summarise(data.labels, data.exams, cv)
    assert metrics["accuracy"] == 0.25
    assert metrics["withinOneClass"] == 0.75
    assert metrics["kappa"] == pytest.approx(0)
    assert metrics["recall"] == [0, 1, 0, 0]
    assert metrics["specificity"] == [1, 0, 1, 1]


def test_interval_treats_an_exam_as_one_observation():
    exams = np.repeat(np.arange(20), 4)
    labels = np.ones(80, dtype=int)
    whole_exams = np.repeat(np.arange(20) % 2, 4).astype(float)
    mixed_exams = np.tile([0.0, 1.0], 40)
    low, high = bootstrap_interval(whole_exams, exams, labels)
    assert low < 0.35 and high > 0.65
    assert bootstrap_interval(mixed_exams, exams, labels) == [0.5, 0.5]


def test_four_views_answer_together():
    labels, exams = np.array([1, 1, 1, 1]), np.array(["a"] * 4)
    views = np.array([[[0.9, 0.1, 0, 0], [0.4, 0.6, 0, 0], [0.4, 0.6, 0, 0], [0.4, 0.6, 0, 0]]])
    answers = CrossValidation(views.argmax(axis=2) + 1, views)
    assert summarise(labels, exams, answers)["accuracy"] == 0.25
    assert summarise_exams(labels, exams, answers)["accuracy"] == 1


def test_original_result_can_still_be_reproduced():
    truth, predicted = legacy.original_split(
        *legacy.load_legacy(ROOT / "data" / "legacy_features.csv")
    )
    assert (truth == predicted).mean() == REPORT["original"]["originalAccuracy"]


def test_published_report_agrees_with_itself():
    current = REPORT["current"]
    untouched, used = REPORT["robustness"][0], REPORT["candidates"][-1]
    for unit, result in (("patches", current), ("exams", current["perExam"])):
        diagonal = sum(result["confusion"][k][k] for k in range(4))
        assert diagonal / np.sum(result["confusion"]) == pytest.approx(result["accuracy"], abs=1e-3)
        assert untouched[unit] == used[unit] == result["accuracy"]
