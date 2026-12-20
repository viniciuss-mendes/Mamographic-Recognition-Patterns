"""Rotation-invariant uniform local binary patterns (Ojala et al., 2002).

Each pixel is compared with eight neighbours on a circle. The neighbours between pixels are
interpolated in whole numbers, so that ties fall on the same side here and in
``web/js/texture.js``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from mammodensity.glcm import FloatArray, IntImage

NEIGHBOURS = 8
BINS = NEIGHBOURS + 2
"""Patterns with 0 to 8 lighter neighbours in a row, and all the irregular ones together."""
_UNIT = 256


def _split(offset: float) -> tuple[int, int]:
    """A position between two pixels, as the first one and the weight of the second."""
    whole = math.floor(offset + 1e-9)
    return whole, round((offset - whole) * _UNIT)


def _neighbour(padded: NDArray[np.int32], radius: int, index: int) -> NDArray[np.int32]:
    """Grey of one neighbour of every inner pixel, in units of 1 / 65536."""
    angle = 2 * math.pi * index / NEIGHBOURS
    (top, down), (left, right) = _split(-radius * math.sin(angle)), _split(radius * math.cos(angle))
    height, width = padded.shape[0] - 1, padded.shape[1] - 1

    def shifted(dy: int, dx: int) -> NDArray[np.int32]:
        y, x = top + dy, left + dx
        return padded[radius + y : height - radius + y, radius + x : width - radius + x]

    total: NDArray[np.int32] = (
        (_UNIT - down) * (_UNIT - right) * shifted(0, 0)
        + (_UNIT - down) * right * shifted(0, 1)
        + down * (_UNIT - right) * shifted(1, 0)
        + down * right * shifted(1, 1)
    )
    return total


def pattern_histogram(image: IntImage, radius: int) -> FloatArray:
    """Share of the inner pixels with each pattern."""
    if min(image.shape) <= 2 * radius:
        raise ValueError(f"image is too small for radius {radius}")
    grey = image.astype(np.int32)
    centre = grey[radius:-radius, radius:-radius] * _UNIT**2
    # One more row and column, read only by neighbours whose weight there is zero.
    padded = np.pad(grey, (0, 1), mode="edge")
    lighter = np.stack([_neighbour(padded, radius, k) >= centre for k in range(NEIGHBOURS)])
    changes = (lighter != np.roll(lighter, 1, axis=0)).sum(axis=0)
    pattern = np.where(changes <= 2, lighter.sum(axis=0), NEIGHBOURS + 1)
    return np.bincount(pattern.ravel(), minlength=BINS) / pattern.size
