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

from mammodensity.dataset import CLASS_LABELS, PATCH_SIZE, Dataset
from mammodensity.features import FeatureConfig, extract
from mammodensity.glcm import FloatArray, IntImage

ALPHA_GRID = (100.0, 10.0, 1.0, 0.1)


def build_search(labels: Any, exams: Any, features: FloatArray) -> GridSearchCV:
    """Scaled logistic regression; the penalty is picked on inner folds that keep exams whole."""
    folds = StratifiedGroupKFold(4, shuffle=True, random_state=0)
    return GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=10_000, tol=1e-8)),
        {"logisticregression__alpha": ALPHA_GRID},
        cv=list(folds.split(features, labels, exams)),
    )


@dataclass(frozen=True)
class Prediction:
    probabilities: FloatArray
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

    @classmethod
    def train(cls, data: Dataset, config: FeatureConfig) -> DensityModel:
        search = build_search(data.labels, data.exams, data.features)
        search.fit(data.features, data.labels)
        pipeline: Pipeline = search.best_estimator_
        scaler, classifier = pipeline[0], pipeline[-1]
        return cls(
            config=config,
            alpha=float(search.best_params_["logisticregression__alpha"]),
            mean=scaler.mean_,
            scale=scaler.scale_,
            coefficients=classifier.coef_,
            intercepts=classifier.intercept_,
            minimum=data.features.min(axis=0),
            maximum=data.features.max(axis=0),
        )

    def predict_features(self, features: FloatArray) -> Prediction:
        scores = self.coefficients @ ((features - self.mean) / self.scale) + self.intercepts
        exponentials = np.exp(scores - scores.max())
        # Measured against the width of the training range, so the limit is unit-free.
        margin = 0.05 * (self.maximum - self.minimum)
        outside = (features < self.minimum - margin) | (features > self.maximum + margin)
        return Prediction(
            probabilities=exponentials / exponentials.sum(),
            out_of_range=[n for n, o in zip(self.config.names, outside, strict=True) if o],
        )

    def predict(self, image: IntImage) -> Prediction:
        if image.shape != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"the model only knows {PATCH_SIZE}x{PATCH_SIZE} patches, got "
                f"{image.shape[1]}x{image.shape[0]}; crop the image, do not resize it"
            )
        return self.predict_features(extract(image, self.config))

    def to_json(self) -> dict[str, Any]:
        return {
            "notice": "Academic study. Not a medical device and not for diagnosis.",
            "classes": list(CLASS_LABELS),
            "patchSize": PATCH_SIZE,
            "features": self.config.to_json(),
            "featureNames": self.config.names,
            "alpha": self.alpha,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercepts": self.intercepts.tolist(),
            "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(),
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> DensityModel:
        return cls(
            config=FeatureConfig.from_json(raw["features"]),
            alpha=raw["alpha"],
            **{
                name: np.array(raw[name])
                for name in ("mean", "scale", "coefficients", "intercepts", "minimum", "maximum")
            },
        )

    @classmethod
    def load(cls, path: Path | None = None) -> DensityModel:
        """Load a model file, or the one shipped with the package."""
        source = path or files("mammodensity") / "model.json"
        return cls.from_json(json.loads(source.read_text(encoding="utf-8")))
