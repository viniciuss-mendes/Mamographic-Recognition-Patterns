"""How sure an answer is: conformal prediction sets and calibration.

A prediction set holds every class that is still plausible, and is built to hold the right one
in a chosen share of the cases (Vovk et al., 2005). Lu et al. (2022) studied it for breast
density.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mammodensity.dataset import CLASSES, VIEWS
from mammodensity.glcm import FloatArray

Labels = NDArray[np.int64]
CONFIDENCE = 0.9


def conformal_threshold(scores: FloatArray, confidence: float = CONFIDENCE) -> float:
    """The lowest probability a class can have and still be plausible.

    ``scores`` are the probabilities given to the right class in exams left out of training.
    """
    rank = math.ceil((len(scores) + 1) * confidence)
    if rank > len(scores):
        return 0.0
    return float(np.sort(scores)[::-1][rank - 1])


def plausible(probabilities: FloatArray, threshold: float) -> NDArray[np.bool_]:
    """Marks the plausible classes. The most likely one always is."""
    marked: NDArray[np.bool_] = probabilities >= threshold
    marked |= probabilities == probabilities.max(axis=-1, keepdims=True)
    return marked


def by_exam(values: NDArray[Any], exams: Any) -> NDArray[Any]:
    """Rearranges one row per patch into exams x views x columns."""
    order = np.argsort(exams, kind="stable")
    grouped: NDArray[Any] = values[order].reshape(-1, len(VIEWS), *values.shape[1:])
    return grouped


def scores_by_views(probabilities: FloatArray, labels: Labels, exams: Any) -> dict[int, FloatArray]:
    """Probability of the right class when 1, 2, 3 or 4 views are averaged, one row per exam."""
    grouped = by_exam(probabilities, exams)
    truth = by_exam(labels, exams)[:, 0] - 1
    scores = {}
    for count in range(1, len(VIEWS) + 1):
        subsets = [list(views) for views in combinations(range(len(VIEWS)), count)]
        averages = np.stack([grouped[:, views].mean(axis=1) for views in subsets], axis=1)
        scores[count] = averages[np.arange(len(truth)), :, truth]
    return scores


def thresholds(probabilities: FloatArray, labels: Labels, exams: Any) -> dict[str, float]:
    """A threshold for each number of views, from answers about exams left out of training."""
    scores = scores_by_views(probabilities, labels, exams)
    return {str(count): conformal_threshold(values.ravel()) for count, values in scores.items()}


def conformal_report(
    probabilities: FloatArray, labels: Labels, exams: Any, views: int, folds: int = 5
) -> dict[str, Any]:
    """Checks the sets on exams that did not help to choose the threshold.

    ``probabilities`` has one row of answers per repeat of the cross-validation.
    """
    covered, sizes, right_when_single = [], [], []
    truth_by_exam = by_exam(labels, exams)[:, 0]
    rng = np.random.default_rng(0)
    for answers in probabilities:
        grouped = by_exam(answers, exams)
        # With one view, each of the four is a case of its own.
        cases = grouped if views == 1 else grouped.mean(axis=1, keepdims=True)
        truth = np.repeat(truth_by_exam[:, None], cases.shape[1], axis=1)
        scores = np.take_along_axis(cases, truth[..., None] - 1, axis=2)[..., 0]
        fold = rng.permutation(np.arange(len(cases)) % folds)
        for k in range(folds):
            threshold = conformal_threshold(scores[fold != k].ravel())
            marked = plausible(cases[fold == k], threshold)
            hit = np.take_along_axis(marked, truth[fold == k][..., None] - 1, axis=2)[..., 0]
            size = marked.sum(axis=2)
            covered += hit.ravel().tolist()
            sizes += size.ravel().tolist()
            right_when_single += hit[size == 1].tolist()
    return {
        "views": views,
        "coverage": float(np.mean(covered)),
        "sizes": [float(np.mean(np.array(sizes) == s)) for s in range(1, len(CLASSES) + 1)],
        "singleAccuracy": float(np.mean(right_when_single)) if right_when_single else None,
    }


def calibration(probabilities: FloatArray, labels: Labels, bins: int = 10) -> dict[str, Any]:
    """Does an answer given with 70% turn out right 70% of the time?"""
    confidence = probabilities.max(axis=-1).ravel()
    hits = (probabilities.argmax(axis=-1) + 1 == labels).ravel()
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = [
        {
            "confidence": float(confidence[index == b].mean()),
            "accuracy": float(hits[index == b].mean()),
            "share": float((index == b).mean()),
        }
        for b in range(bins)
        if (index == b).any()
    ]
    error = sum(r["share"] * abs(r["confidence"] - r["accuracy"]) for r in rows)
    return {"bins": rows, "expectedError": float(error)}
