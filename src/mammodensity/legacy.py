"""The 2022 classifier, kept so the new numbers can be compared with the old ones.

``data/legacy_features.csv`` is the original ``dataBase.csv``, untouched: 35 descriptors
and the class, one row per patch, without a header. The original program read it with
``pandas.read_csv``, which took the first patch for a header and trained on 399 rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from mammodensity.glcm import FloatArray

ORIGINAL_SEED = 1182


def load_legacy(path: Path) -> tuple[FloatArray, NDArray[np.int64]]:
    table = np.loadtxt(path, delimiter=",")
    return table[:, :35], table[:, 35].astype(np.int64)


def build_classifier() -> SVC:
    return SVC(kernel="linear", C=0.65)


def original_split(
    features: FloatArray, labels: NDArray[np.int64], seed: int = ORIGINAL_SEED
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Truth and prediction of the original hold-out: 25 % at random, first row lost."""
    x_train, x_test, y_train, y_test = train_test_split(
        features[1:], labels[1:], train_size=0.75, test_size=0.25, random_state=seed
    )
    return y_test, build_classifier().fit(x_train, y_train).predict(x_test)
