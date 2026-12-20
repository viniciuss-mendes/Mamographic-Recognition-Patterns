"""Turn a patch into the fixed feature vector used by the classifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from mammodensity.glcm import (
    ANGLES_DEG,
    DESCRIPTORS,
    FloatArray,
    IntImage,
    cooccurrence,
    describe,
    pixel_offset,
    quantise,
)

PERCENTILES = (5, 25, 50, 75, 95)
INTENSITY_NAMES = ("mean", "std", "skewness", *(f"p{p}" for p in PERCENTILES))


@dataclass(frozen=True)
class FeatureConfig:
    """What to measure. Distances are in pixels, so they only suit patches of one scale."""

    levels: int = 32
    distances: tuple[int, ...] = (1, 2, 4, 8, 16)
    texture: bool = True
    intensity: bool = True

    def __post_init__(self) -> None:
        if not (self.texture or self.intensity):
            raise ValueError("select texture, intensity or both")

    @property
    def names(self) -> list[str]:
        names: list[str] = []
        if self.texture:
            names += [f"{name}_d{d}" for d in self.distances for name in DESCRIPTORS]
        if self.intensity:
            names += [f"intensity_{name}" for name in INTENSITY_NAMES]
        return names

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "distances": list(self.distances)}

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> FeatureConfig:
        return cls(**{**raw, "distances": tuple(raw["distances"])})


def texture_features(image: IntImage, config: FeatureConfig) -> FloatArray:
    """Each descriptor averaged over the four directions, for every distance."""
    quantised = quantise(image, config.levels)
    return np.concatenate(
        [
            np.mean(
                [
                    describe(cooccurrence(quantised, pixel_offset(d, a), config.levels))
                    for a in ANGLES_DEG
                ],
                axis=0,
            )
            for d in config.distances
        ]
    )


def intensity_features(image: IntImage) -> FloatArray:
    """First-order statistics of the raw grey values."""
    pixels = image.astype(np.float64).ravel()
    mean, std = pixels.mean(), pixels.std()
    skewness = ((pixels - mean) ** 3).mean() / std**3 if std > 0 else 0.0
    return np.array([mean, std, skewness, *np.percentile(pixels, PERCENTILES)])


def extract(image: IntImage, config: FeatureConfig) -> FloatArray:
    """Feature vector of one 8-bit grey image, ordered as ``config.names``."""
    if image.ndim != 2:
        raise ValueError(f"expected a 2-D grey image, got shape {image.shape}")
    parts = []
    if config.texture:
        parts.append(texture_features(image, config))
    if config.intensity:
        parts.append(intensity_features(image))
    return np.concatenate(parts)
