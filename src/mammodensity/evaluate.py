"""Measure the classifiers without letting one exam sit on both sides of a split."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold

from mammodensity import legacy
from mammodensity.alterations import TRAINING, UNSEEN, alter
from mammodensity.dataset import CLASSES, VIEWS, Dataset, Sample, load_image
from mammodensity.features import FeatureConfig, extract
from mammodensity.glcm import FloatArray
from mammodensity.model import FOLDS, exam_folds, fit_classifier
from mammodensity.uncertainty import CONFIDENCE, by_exam, calibration, conformal_report

Labels = NDArray[np.int64]
# (training features, labels, exams) -> a fitted classifier
Fitter = Callable[[FloatArray, Labels, Any], Any]


@dataclass(frozen=True)
class CrossValidation:
    """Out-of-fold predictions: one row per repeat, one column per patch."""

    predicted: Labels
    probabilities: FloatArray | None


def fit_legacy(x: FloatArray, y: Labels, exams: Any) -> Any:
    return legacy.build_classifier().fit(x, y)


def cross_validate(
    x: FloatArray,
    y: Labels,
    exams: Any,
    fit: Fitter,
    repeats: int,
    tests: Sequence[FloatArray],
    *,
    grouped: bool = True,
    jobs: int = 1,
) -> list[CrossValidation]:
    """Repeated stratified CV, with one result for each table of ``tests``.

    The tables hold the same patches as ``x``, as they are or altered.
    ``grouped=False`` reproduces the leak on purpose.
    """

    def repeat(seed: int) -> tuple[Labels, FloatArray | None]:
        if grouped:
            folds = exam_folds(y, exams, seed)
        else:
            splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
            folds = list(splitter.split(x, y))
        predicted = np.zeros((len(tests), len(y)), dtype=np.int64)
        probabilities = np.zeros((len(tests), len(y), len(CLASSES)))
        scored = False
        for train, test in folds:
            classifier = fit(x[train], y[train], exams[train])
            scored = hasattr(classifier, "predict_proba")
            for i, table in enumerate(tests):
                predicted[i, test] = classifier.predict(table[test])
                if scored:
                    probabilities[i, test] = classifier.predict_proba(table[test])
        return predicted, probabilities if scored else None

    runs = Parallel(n_jobs=jobs)(delayed(repeat)(seed) for seed in range(repeats))
    return [
        CrossValidation(
            np.array([predicted[i] for predicted, _ in runs]),
            None if runs[0][1] is None else np.array([scores[i] for _, scores in runs]),
        )
        for i in range(len(tests))
    ]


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
        "kappa": float(np.mean([cohen_kappa_score(y, p) for p in cv.predicted])),
        "denseKappa": float(np.mean([cohen_kappa_score(y >= 3, p >= 3) for p in cv.predicted])),
        "withinOneClass": float((np.abs(cv.predicted - y) <= 1).mean()),
        "denseVsNonDense": float(((cv.predicted >= 3) == (y >= 3)).mean()),
        "recall": [float(v) for v in matrix.diagonal() / matrix.sum(axis=1)],
        "specificity": [float(v) for v in specificities],
        "confusion": [[round(float(v), 2) for v in row] for row in matrix],
    }


def summarise_exams(y: Labels, exams: Any, cv: CrossValidation) -> dict[str, Any]:
    """The same metrics when the four views of an exam are averaged into a single answer."""
    assert cv.probabilities is not None
    names = np.unique(exams)
    truth = by_exam(y, exams)[:, 0]
    averages = np.array([by_exam(p, exams).mean(axis=1) for p in cv.probabilities])
    return summarise(truth, names, CrossValidation(averages.argmax(axis=2) + 1, averages))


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
        classifier = fit_legacy(x[train], y[train], exams[train])
        return float((classifier.predict(x[test]) == y[test]).mean())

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


def altered_tables(data: Dataset, config: FeatureConfig, jobs: int = 1) -> dict[str, FloatArray]:
    """The features of every patch after each change of ``UNSEEN``."""

    def measure(sample: Sample) -> list[FloatArray]:
        image = load_image(sample.path)
        return [extract(alter(image, change), config) for change in UNSEEN.values()]

    rows = np.array(Parallel(n_jobs=jobs)(delayed(measure)(s) for s in data.samples))
    return dict(zip(UNSEEN, rows.swapaxes(0, 1), strict=True))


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

    untouched = data.features
    altered = altered_tables(data, config, jobs)
    tables = {
        "As it is": untouched,
        **{name: data.variants[:, i] for i, name in enumerate(TRAINING, start=1)},
        **altered,
    }

    def run(
        x: FloatArray, fit: Fitter, tests: Sequence[FloatArray], *, grouped: bool = True
    ) -> list[CrossValidation]:
        return cross_validate(x, y, exams, fit, repeats, tests, grouped=grouped, jobs=jobs)

    def accuracies(cv: CrossValidation) -> dict[str, float]:
        return {
            "patches": float((cv.predicted == y).mean()),
            "exams": summarise_exams(y, exams, cv)["accuracy"],
        }

    by_table = run(data.variants, fit_classifier, list(tables.values()))
    plain = run(data.variants[:, :1], fit_classifier, list(tables.values()))
    current = by_table[0]
    [old] = run(legacy_x, fit_legacy, [legacy_x])
    assert current.probabilities is not None
    gain = (current.predicted == y).mean(axis=0) - (old.predicted == y).mean(axis=0)
    families = np.array(config.groups)

    def candidate(*names: str) -> dict[str, Any]:
        columns = np.isin(families, names)
        [cv] = run(data.variants[:, :, columns], fit_classifier, [untouched[:, columns]])
        return {"groups": list(names), **accuracies(cv)}

    def ungrouped(x: FloatArray, fit: Fitter, test: FloatArray) -> float:
        [cv] = run(x, fit, [test], grouped=False)
        return float((cv.predicted == y).mean())

    return {
        "dataset": {
            "patches": len(y),
            "exams": len(np.unique(exams)),
            "viewsPerExam": len(VIEWS),
            "patchesPerClass": [int((y == c).sum()) for c in CLASSES],
            "grouping": grouping_probe(untouched, y, exams),
        },
        "protocol": {"folds": FOLDS, "repeats": repeats, "groupedBy": "exam"},
        "current": {
            **summarise(y, exams, current),
            "perExam": summarise_exams(y, exams, current),
            "ungroupedAccuracy": ungrouped(data.variants, fit_classifier, untouched),
        },
        "legacy": {
            **summarise(y, exams, old),
            "ungroupedAccuracy": ungrouped(legacy_x, fit_legacy, legacy_x),
        },
        "gain": {"mean": float(gain.mean()), "interval": bootstrap_interval(gain, exams, y)},
        "candidates": [
            candidate("Brightness"),
            candidate("Fine texture", "Coarse texture"),
            candidate("Local patterns"),
            candidate("Fine texture", "Coarse texture", "Brightness"),
            candidate("Local patterns", "Brightness"),
            {"groups": list(dict.fromkeys(config.groups)), **accuracies(current)},
        ],
        "calibration": calibration(current.probabilities, y),
        "conformal": {
            "confidence": CONFIDENCE,
            "reports": [
                conformal_report(current.probabilities, y, exams, views)
                for views in (1, len(VIEWS))
            ],
        },
        "robustness": [
            {
                "change": name,
                "trained": name in TRAINING,
                **accuracies(cv),
                "withoutCopies": accuracies(before),
            }
            for name, cv, before in zip(tables, by_table, plain, strict=True)
        ],
        "original": legacy_study(legacy_x, legacy_y, exams, splits, jobs),
    }
