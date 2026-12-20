"""Train the classifier and store it as plain JSON that Python and the browser both read."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from mammodensity.dataset import CLASS_LABELS, CLASSES, PATCH_SIZE, VIEWS, Dataset
from mammodensity.features import FeatureConfig, extract
from mammodensity.glcm import FloatArray, IntImage
from mammodensity.uncertainty import plausible, thresholds

ALPHA_GRID = (1000.0, 100.0, 10.0, 1.0)
FOLDS = 5
NOTICE = "Academic study. Not a medical device and not for diagnosis."


def fit_classifier(variants: FloatArray, labels: Any, exams: Any) -> GridSearchCV:
    """Scaled logistic regression; the penalty is picked on inner folds that keep exams whole.

    ``variants`` is patches x copies x features: the altered copies count as further patches.
    """
    copies = variants.shape[1]
    features = variants.reshape(-1, variants.shape[2])
    labels, exams = np.repeat(labels, copies), np.repeat(exams, copies)
    folds = StratifiedGroupKFold(4, shuffle=True, random_state=0)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=10_000, tol=1e-6)),
        {"logisticregression__alpha": ALPHA_GRID},
        cv=list(folds.split(features, labels, exams)),
    )
    return search.fit(features, labels)


def exam_folds(labels: Any, exams: Any, seed: int) -> list[tuple[Any, Any]]:
    """Training and test rows of each fold, with every exam whole on one side."""
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, exams))


@dataclass(frozen=True)
class Prediction:
    probabilities: FloatArray
    plausible: list[str]
    out_of_range: list[str]

    @property
    def label(self) -> str:
        return CLASS_LABELS[int(self.probabilities.argmax())]


@dataclass(frozen=True)
class DensityModel:
    config: FeatureConfig
    alpha: float
    mean: FloatArray
    scale: FloatArray
    coefficients: FloatArray
    intercepts: FloatArray
    minimum: FloatArray
    maximum: FloatArray
    thresholds: dict[str, float]
    """Lowest plausible probability, for each number of views in the answer."""

    @classmethod
    def fit(
        cls, data: Dataset, config: FeatureConfig, rows: Any, limits: dict[str, float]
    ) -> DensityModel:
        x = data.variants[rows]
        search = fit_classifier(x, data.labels[rows], data.exams[rows])
        pipeline: Pipeline = search.best_estimator_
        scaler, classifier = pipeline[0], pipeline[-1]
        return cls(
            config=config,
            alpha=float(search.best_params_["logisticregression__alpha"]),
            mean=scaler.mean_,
            scale=scaler.scale_,
            coefficients=classifier.coef_,
            intercepts=classifier.intercept_,
            minimum=x.min(axis=(0, 1)),
            maximum=x.max(axis=(0, 1)),
            thresholds=limits,
        )

    def scores(self, features: FloatArray) -> FloatArray:
        result: FloatArray = (
            self.coefficients @ ((features - self.mean) / self.scale) + self.intercepts
        )
        return result

    def probabilities(self, features: FloatArray) -> FloatArray:
        scores = self.scores(features)
        exponentials = np.exp(scores - scores.max())
        result: FloatArray = exponentials / exponentials.sum()
        return result

    def explain(self, features: FloatArray) -> dict[str, FloatArray]:
        """How much each family of features speaks for each class, against an average patch.

        The model is linear, so this is the answer itself taken apart, not an estimate of it.
        """
        weights = self.coefficients - self.coefficients.mean(axis=0)
        parts = weights * ((features - self.mean) / self.scale)
        groups = np.array(self.config.groups)
        return {g: parts[:, groups == g].sum(axis=1) for g in dict.fromkeys(self.config.groups)}

    def out_of_range(self, features: FloatArray) -> list[str]:
        # Measured against the width of the training range, so the limit is unit-free.
        margin = 0.05 * (self.maximum - self.minimum)
        outside = (features < self.minimum - margin) | (features > self.maximum + margin)
        return [n for n, o in zip(self.config.names, outside, strict=True) if o]

    def predict(self, *images: IntImage) -> Prediction:
        """One answer for up to four views of the same exam."""
        if not 1 <= len(images) <= len(VIEWS):
            raise ValueError(f"an exam has 1 to {len(VIEWS)} views, got {len(images)}")
        for image in images:
            if image.shape != (PATCH_SIZE, PATCH_SIZE):
                raise ValueError(
                    f"the model only knows {PATCH_SIZE}x{PATCH_SIZE} patches, got "
                    f"{image.shape[1]}x{image.shape[0]}; crop the image, do not resize it"
                )
        features = [extract(image, self.config) for image in images]
        probabilities = np.mean([self.probabilities(f) for f in features], axis=0)
        marked = plausible(probabilities, self.thresholds[str(len(images))])
        outside = {name for f in features for name in self.out_of_range(f)}
        return Prediction(
            probabilities=probabilities,
            plausible=[c for c, m in zip(CLASS_LABELS, marked, strict=True) if m],
            out_of_range=[name for name in self.config.names if name in outside],
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "features": self.config.to_json(),
            "thresholds": self.thresholds,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercepts": self.intercepts.tolist(),
            "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(),
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> DensityModel:
        arrays = ("mean", "scale", "coefficients", "intercepts", "minimum", "maximum")
        return cls(
            config=FeatureConfig.from_json(raw["features"]),
            alpha=raw["alpha"],
            thresholds=raw["thresholds"],
            **{name: np.array(raw[name]) for name in arrays},
        )

    @classmethod
    def load(cls, path: Path | None = None) -> DensityModel:
        """Load a model file, or the one shipped with the package."""
        source = path or files("mammodensity") / "model.json"
        return cls.from_json(json.loads(source.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TrainedModels:
    """The model trained on everything, and those that answer about the exams of the collection."""

    final: DensityModel
    folds: list[DensityModel]
    fold_of_exam: dict[str, int]

    @classmethod
    def train(cls, data: Dataset, config: FeatureConfig) -> TrainedModels:
        """The probabilities of left-out exams also give the limits of what is plausible."""
        splits = exam_folds(data.labels, data.exams, seed=0)
        folds = [DensityModel.fit(data, config, train, {}) for train, _ in splits]
        held_out = np.zeros((len(data.labels), len(CLASSES)))
        fold_of_exam: dict[str, int] = {}
        for index, (model, (_, test)) in enumerate(zip(folds, splits, strict=True)):
            held_out[test] = [model.probabilities(row) for row in data.features[test]]
            fold_of_exam |= {str(exam): index for exam in data.exams[test]}
        limits = thresholds(held_out, data.labels, data.exams)
        everything = np.arange(len(data.labels))
        return cls(
            final=DensityModel.fit(data, config, everything, limits),
            folds=[DensityModel(**{**vars(m), "thresholds": limits}) for m in folds],
            fold_of_exam=dict(sorted(fold_of_exam.items())),
        )

    def to_json(self) -> dict[str, Any]:
        """Everything the site needs."""
        config = self.final.config
        return {
            "notice": NOTICE,
            "classes": list(CLASS_LABELS),
            "patchSize": PATCH_SIZE,
            "featureNames": config.names,
            "featureGroups": config.groups,
            "foldOfExam": self.fold_of_exam,
            "final": self.final.to_json(),
            "folds": [model.to_json() for model in self.folds],
        }
