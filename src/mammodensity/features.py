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
from mammodensity.lbp import BINS, pattern_histogram

PERCENTILES = (5, 25, 50, 75, 95)
INTENSITY_NAMES = ("mean", "std", "skewness", *(f"p{p}" for p in PERCENTILES))
FINE_DISTANCE = 2
"""Up to this distance, in pixels, texture counts as fine."""


@dataclass(frozen=True)
class FeatureConfig:
    """What to measure. Distances are in pixels, so they only suit patches of one scale."""

    levels: int = 32
    distances: tuple[int, ...] = (1, 2, 4, 8, 16)
    radii: tuple[int, ...] = (1, 2, 4)
    intensity: bool = True

    def __post_init__(self) -> None:
        if not (self.distances or self.radii or self.intensity):
            raise ValueError("there is nothing to measure")

    @property
    def names(self) -> list[str]:
        names = [f"{name}_d{d}" for d in self.distances for name in DESCRIPTORS]
        names += [f"pattern{b}_r{r}" for r in self.radii for b in range(BINS)]
        if self.intensity:
            names += [f"intensity_{name}" for name in INTENSITY_NAMES]
        return names

    @property
    def groups(self) -> list[str]:
        """The family of each feature, used to explain an answer."""
        groups = []
        for distance in self.distances:
            group = "Fine texture" if distance <= FINE_DISTANCE else "Coarse texture"
            groups += [group] * len(DESCRIPTORS)
        groups += ["Local patterns"] * (BINS * len(self.radii))
        if self.intensity:
            groups += ["Brightness"] * len(INTENSITY_NAMES)
        return groups

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "distances": list(self.distances), "radii": list(self.radii)}

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> FeatureConfig:
        return cls(**{**raw, "distances": tuple(raw["distances"]), "radii": tuple(raw["radii"])})


def texture_features(image: IntImage, levels: int, distance: int) -> FloatArray:
    """Each descriptor averaged over the four directions."""
    quantised = quantise(image, levels)
    by_angle = [
        describe(cooccurrence(quantised, pixel_offset(distance, angle), levels))
        for angle in ANGLES_DEG
    ]
    return np.mean(by_angle, axis=0, dtype=np.float64)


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
    parts = [texture_features(image, config.levels, d) for d in config.distances]
    parts += [pattern_histogram(image, r) for r in config.radii]
    if config.intensity:
        parts.append(intensity_features(image))
    return np.concatenate(parts)
