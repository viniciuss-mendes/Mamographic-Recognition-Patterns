"""Grey-level co-occurrence matrices and the Haralick descriptors read from them.

Written against NumPy only, so the same arithmetic can be mirrored line by line in
``web/js/texture.js``. The test suite checks this module against scikit-image and the
JavaScript port against this module.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

IntImage = NDArray[np.integer]
FloatArray = NDArray[np.float64]

ANGLES_DEG = (0, 45, 90, 135)
DESCRIPTORS = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "entropy",
    "correlation",
)


def quantise(image: IntImage, levels: int) -> NDArray[np.int64]:
    """Map 8-bit grey values to ``levels`` equal bins (fixed bins, not min-max stretched)."""
    if not 2 <= levels <= 256:
        raise ValueError(f"levels must be between 2 and 256, got {levels}")
    return (image.astype(np.int64) * levels) // 256


def pixel_offset(distance: int, angle_deg: int) -> tuple[int, int]:
    """Row and column displacement, rounded to the pixel grid as scikit-image does."""
    angle = math.radians(angle_deg)
    return round(math.sin(angle) * distance), round(math.cos(angle) * distance)


def cooccurrence(quantised: NDArray[np.int64], offset: tuple[int, int], levels: int) -> FloatArray:
    """Symmetric co-occurrence matrix, normalised to probabilities."""
    dy, dx = offset
    height, width = quantised.shape
    if dy < 0:
        raise ValueError("offsets must point down or sideways")
    if height <= dy or width <= abs(dx):
        raise ValueError(f"image {width}x{height} is too small for offset {offset}")
    first = quantised[: height - dy, max(0, -dx) : width - max(0, dx)]
    second = quantised[dy:, max(0, dx) : width + min(0, dx)]
    counts = np.bincount((first * levels + second).ravel(), minlength=levels * levels)
    matrix = counts.reshape(levels, levels).astype(np.float64)
    matrix += matrix.T.copy()
    return matrix / matrix.sum()


def describe(matrix: FloatArray) -> FloatArray:
    """The six descriptors of one matrix, ordered as :data:`DESCRIPTORS`."""
    i, j = np.indices(matrix.shape)
    difference = np.abs(i - j)
    mean = (i * matrix).sum()
    variance = ((i - mean) ** 2 * matrix).sum()
    covariance = ((i - mean) * (j - mean) * matrix).sum()
    nonzero = matrix[matrix > 0]
    return np.array(
        [
            (difference**2 * matrix).sum(),
            (difference * matrix).sum(),
            (matrix / (1 + difference**2)).sum(),
            math.sqrt((matrix**2).sum()),
            -(nonzero * np.log2(nonzero)).sum() + 0.0,
            # A flat patch has no variance; by convention it is perfectly correlated.
            covariance / variance if variance > 1e-15 else 1.0,
        ]
    )
