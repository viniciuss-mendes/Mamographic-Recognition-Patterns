import json

import numpy as np
import pytest

from conftest import ROOT
from mammodensity import legacy
from mammodensity.evaluate import bootstrap_interval, cross_validate, exam_accuracy, summarise

REPORT = json.loads((ROOT / "web" / "data" / "evaluation.json").read_text("utf-8"))


@pytest.mark.parametrize("grouped", [True, False])
def test_exams_are_split_only_when_asked(data, grouped):
    shared = []

    def spy(x, y, exams, x_test):
        shared.append((set(exams), x_test))
        return np.ones(len(x_test), dtype=int), None

    cross_validate(data.features, data.labels, data.exams, spy, 2, grouped=grouped)
    exam_of = {row.tobytes(): e for e, row in zip(data.exams, data.features, strict=True)}
    leaks = [len(train & {exam_of[r.tobytes()] for r in test}) for train, test in shared]
    assert len(leaks) == 10
    assert all(n == 0 for n in leaks) if grouped else all(n > 0 for n in leaks)


def test_every_patch_is_answered_once_per_repeat(data):
    def fit(x, y, exams, x_test):
        return np.full(len(x_test), 2), None

    cv = cross_validate(data.features, data.labels, data.exams, fit, 3)
    assert (cv.predicted == 2).all()
    metrics = summarise(data.labels, data.exams, cv)
    assert metrics["accuracy"] == 0.25
    assert metrics["withinOneClass"] == 0.75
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
    votes = np.array([[[0.9, 0.1, 0, 0], [0.4, 0.6, 0, 0], [0.4, 0.6, 0, 0], [0.4, 0.6, 0, 0]]])
    assert exam_accuracy(labels, exams, votes)["accuracy"] == 1


def test_original_result_can_still_be_reproduced():
    truth, predicted = legacy.original_split(
        *legacy.load_legacy(ROOT / "data" / "legacy_features.csv")
    )
    assert (truth == predicted).mean() == REPORT["original"]["originalAccuracy"]


def test_published_votes_agree_with_the_published_accuracy(data):
    votes = np.array([[int(n) for n in v.split()] for v in REPORT["votes"].values()])
    names = [f"{s.density}/{s.path.name}" for s in data.samples]
    assert list(REPORT["votes"]) == names
    assert (votes.sum(axis=1) == REPORT["protocol"]["repeats"]).all()
    right = votes[np.arange(len(votes)), data.labels - 1].sum() / votes.sum()
    assert right == pytest.approx(REPORT["current"]["accuracy"])
