"""Measure the classifiers without letting one exam sit on both sides of a split."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold

from mammodensity import legacy
from mammodensity.dataset import CLASSES, VIEWS, Dataset
from mammodensity.features import FeatureConfig
from mammodensity.glcm import FloatArray
from mammodensity.model import build_search

Labels = NDArray[np.int64]
# (train features, train labels, train exams, test features) -> (predicted labels, probabilities)
Fitter = Callable[[FloatArray, Labels, Any, FloatArray], tuple[Labels, FloatArray | None]]

FOLDS = 5


@dataclass(frozen=True)
class CrossValidation:
    """Out-of-fold predictions: one row per repeat, one column per patch."""

    predicted: Labels
    probabilities: FloatArray | None


def fit_current(
    x: FloatArray, y: Labels, exams: Any, x_test: FloatArray
) -> tuple[Labels, FloatArray]:
    search = build_search(y, exams, x).fit(x, y)
    probabilities = search.predict_proba(x_test)
    return np.array(CLASSES)[probabilities.argmax(axis=1)], probabilities


def fit_legacy(x: FloatArray, y: Labels, exams: Any, x_test: FloatArray) -> tuple[Labels, None]:
    return legacy.build_classifier().fit(x, y).predict(x_test), None


def _one_repeat(
    x: FloatArray, y: Labels, exams: Any, fit: Fitter, seed: int, grouped: bool
) -> tuple[Labels, FloatArray | None]:
    predicted = np.zeros(len(y), dtype=np.int64)
    probabilities = np.zeros((len(y), len(CLASSES)))
    has_scores = False
    splitter = StratifiedGroupKFold if grouped else StratifiedKFold
    folds = splitter(FOLDS, shuffle=True, random_state=seed).split(x, y, exams if grouped else None)
    for train, test in folds:
        labels, scores = fit(x[train], y[train], exams[train], x[test])
        predicted[test] = labels
        if scores is not None:
            probabilities[test] = scores
            has_scores = True
    return predicted, probabilities if has_scores else None


def cross_validate(
    x: FloatArray,
    y: Labels,
    exams: Any,
    fit: Fitter,
    repeats: int,
    *,
    grouped: bool = True,
    jobs: int = 1,
) -> CrossValidation:
    """Repeated stratified CV. ``grouped=False`` reproduces the leak on purpose."""
    runs = Parallel(n_jobs=jobs)(
        delayed(_one_repeat)(x, y, exams, fit, seed, grouped) for seed in range(repeats)
    )
    scores = [s for _, s in runs if s is not None]
    return CrossValidation(np.array([p for p, _ in runs]), np.array(scores) if scores else None)


def bootstrap_interval(
    per_patch: FloatArray, exams: Any, labels: Labels, rounds: int = 5000
) -> list[float]:
    """95 % interval of a mean, resampling whole exams within each class."""
    rng = np.random.default_rng(0)
    draws = np.zeros(rounds)
    for label in np.unique(labels):
        in_class = labels == label
        means = np.array(
            [per_patch[in_class & (exams == e)].mean() for e in np.unique(exams[in_class])]
        )
        picks = rng.integers(len(means), size=(rounds, len(means)))
        draws += means[picks].mean(axis=1) * in_class.mean()
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def summarise(y: Labels, exams: Any, cv: CrossValidation) -> dict[str, Any]:
    """Metrics averaged over the repeats."""
    hits = cv.predicted == y
    matrix = np.mean([confusion_matrix(y, p, labels=CLASSES) for p in cv.predicted], axis=0)
    specificities = [
        1 - (matrix[:, k].sum() - matrix[k, k]) / (matrix.sum() - matrix[k].sum())
        for k in range(len(CLASSES))
    ]
    return {
        "accuracy": float(hits.mean()),
        "accuracyInterval": bootstrap_interval(hits.mean(axis=0), exams, y),
        "macroF1": float(np.mean([f1_score(y, p, average="macro") for p in cv.predicted])),
        "weightedKappa": float(
            np.mean([cohen_kappa_score(y, p, weights="quadratic") for p in cv.predicted])
        ),
        "withinOneClass": float((np.abs(cv.predicted - y) <= 1).mean()),
        "denseVsNonDense": float(((cv.predicted >= 3) == (y >= 3)).mean()),
        "recall": [float(v) for v in matrix.diagonal() / matrix.sum(axis=1)],
        "specificity": [float(v) for v in specificities],
        "confusion": [[round(float(v), 2) for v in row] for row in matrix],
    }


def exam_accuracy(y: Labels, exams: Any, probabilities: FloatArray) -> dict[str, Any]:
    """Accuracy when the four views of an exam are averaged into a single answer."""
    names, first = np.unique(exams, return_index=True)
    truth = y[first]
    hits = np.array(
        [
            [
                CLASSES[p[exams == n].mean(axis=0).argmax()] == t
                for n, t in zip(names, truth, strict=True)
            ]
            for p in probabilities
        ],
        dtype=np.float64,
    )
    return {
        "exams": len(names),
        "accuracy": float(hits.mean()),
        "accuracyInterval": bootstrap_interval(hits.mean(axis=0), names, truth),
    }


def votes_per_patch(data: Dataset, cv: CrossValidation) -> dict[str, str]:
    """How often each class was the answer while the exam of the patch was left out."""
    return {
        f"{sample.density}/{sample.path.name}": " ".join(str((votes == c).sum()) for c in CLASSES)
        for sample, votes in zip(data.samples, cv.predicted.T, strict=True)
    }


def grouping_probe(x: FloatArray, y: Labels, exams: Any, rounds: int = 2000) -> dict[str, Any]:
    """Do patches sharing a case number look more alike than chance allows?

    The case numbers are shuffled within each class, so class differences cannot explain
    a small spread. A low p-value supports reading the number as an exam.
    """
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    rng = np.random.default_rng(0)
    by_exam = np.argsort(exams, kind="stable").reshape(-1, len(VIEWS))

    def spread(groups: NDArray[np.int64]) -> float:
        members = z[groups]
        return float(np.linalg.norm(members - members.mean(axis=1, keepdims=True), axis=2).mean())

    observed = spread(by_exam)
    shuffled = np.zeros(rounds)
    for r in range(rounds):
        order = by_exam.ravel().copy()
        for label in CLASSES:
            mask = y[order] == label
            order[mask] = rng.permutation(order[mask])
        shuffled[r] = spread(order.reshape(by_exam.shape))
    return {
        "observedSpread": observed,
        "shuffledSpread": float(shuffled.mean()),
        "pValue": float((np.sum(shuffled <= observed) + 1) / (rounds + 1)),
        "rounds": rounds,
    }


def legacy_study(
    x: FloatArray, y: Labels, exams: Any, splits: int, jobs: int = 1
) -> dict[str, Any]:
    """How much of the original accuracy came from the choice of the random seed."""

    def seed_accuracy(seed: int) -> float:
        truth, predicted = legacy.original_split(x, y, seed)
        return float((truth == predicted).mean())

    def grouped_accuracy(train: Labels, test: Labels) -> float:
        labels, _ = fit_legacy(x[train], y[train], exams[train], x[test])
        return float((labels == y[test]).mean())

    truth, predicted = legacy.original_split(x, y)
    parallel = Parallel(n_jobs=jobs)
    by_seed = parallel(delayed(seed_accuracy)(seed) for seed in range(splits))
    by_exam = GroupShuffleSplit(splits, test_size=0.25, random_state=0).split(x, y, exams)
    grouped = parallel(delayed(grouped_accuracy)(train, test) for train, test in by_exam)
    edges = np.arange(0.40, 0.82, 0.02) - 0.005  # bin edges between the possible percentages
    return {
        "seed": legacy.ORIGINAL_SEED,
        "originalAccuracy": float((truth == predicted).mean()),
        "originalConfusion": confusion_matrix(truth, predicted, labels=CLASSES).tolist(),
        "splits": splits,
        "randomSplits": {
            "mean": float(np.mean(by_seed)),
            "min": min(by_seed),
            "max": max(by_seed),
            "range95": [float(v) for v in np.percentile(by_seed, [2.5, 97.5])],
            "histogram": {
                "edges": [round(float(e), 3) for e in edges],
                "counts": np.histogram(by_seed, edges)[0].tolist(),
            },
        },
        "groupedSplitsMean": float(np.mean(grouped)),
    }


def evaluate(
    data: Dataset,
    config: FeatureConfig,
    legacy_table: tuple[FloatArray, Labels],
    *,
    repeats: int = 10,
    splits: int = 1000,
    jobs: int = 1,
) -> dict[str, Any]:
    """Every number quoted in the README and on the site."""
    y, exams = data.labels, data.exams
    legacy_x, legacy_y = legacy_table
    if not np.array_equal(legacy_y, y):
        raise ValueError("legacy table and images are not in the same order")

    def run(x: FloatArray, fit: Fitter, *, grouped: bool = True) -> CrossValidation:
        return cross_validate(x, y, exams, fit, repeats, grouped=grouped, jobs=jobs)

    current = run(data.features, fit_current)
    old = run(legacy_x, fit_legacy)
    assert current.probabilities is not None
    gain = (current.predicted == y).mean(axis=0) - (old.predicted == y).mean(axis=0)
    texture = np.array([not n.startswith("intensity_") for n in config.names])

    def accuracy(x: FloatArray, fit: Fitter, *, grouped: bool = True) -> float:
        return float((run(x, fit, grouped=grouped).predicted == y).mean())

    return {
        "dataset": {
            "patches": len(y),
            "exams": len(np.unique(exams)),
            "viewsPerExam": len(VIEWS),
            "patchesPerClass": [int((y == c).sum()) for c in CLASSES],
            "grouping": grouping_probe(data.features, y, exams),
        },
        "protocol": {"folds": FOLDS, "repeats": repeats, "groupedBy": "exam"},
        "current": {
            **summarise(y, exams, current),
            "perExam": exam_accuracy(y, exams, current.probabilities),
            "ungroupedAccuracy": accuracy(data.features, fit_current, grouped=False),
        },
        "legacy": {
            **summarise(y, exams, old),
            "ungroupedAccuracy": accuracy(legacy_x, fit_legacy, grouped=False),
        },
        "gain": {"mean": float(gain.mean()), "interval": bootstrap_interval(gain, exams, y)},
        "ablation": {
            "textureOnly": accuracy(data.features[:, texture], fit_current),
            "intensityOnly": accuracy(data.features[:, ~texture], fit_current),
        },
        "original": legacy_study(legacy_x, legacy_y, exams, splits, jobs),
        "votes": votes_per_patch(data, current),
    }
