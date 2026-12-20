"""Changes to a picture that do not change the breast: scanner noise, focus, exposure."""

from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter

from mammodensity.glcm import FloatArray, IntImage

Alteration = Callable[[IntImage], FloatArray | IntImage]


def noise(deviation: float) -> Alteration:
    """Gaussian noise, always the same for the same image."""
    return lambda image: (
        image + np.random.default_rng(int(image.sum())).normal(0, deviation, image.shape)
    )


def blur(radius: float) -> Alteration:
    return lambda image: np.asarray(
        Image.fromarray(image.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius))
    )


def jpeg(quality: int) -> Alteration:
    def compress(image: IntImage) -> IntImage:
        buffer = io.BytesIO()
        Image.fromarray(image.astype(np.uint8)).save(buffer, "JPEG", quality=quality)
        return np.asarray(Image.open(buffer))

    return compress


def exposure(contrast: float, shift: float) -> Alteration:
    return lambda image: 128 + contrast * (image.astype(np.float64) - 128) + shift


def alter(image: IntImage, alteration: Alteration) -> IntImage:
    """Apply a change and go back to 8-bit grey."""
    result: IntImage = np.clip(np.rint(alteration(image)), 0, 255).astype(np.uint8)
    return result


TRAINING: dict[str, Alteration] = {
    "Light noise": noise(2),
    "Noise": noise(4),
    "Blur": blur(1),
}
"""Copies of every patch that the model also learns from."""

UNSEEN: dict[str, Alteration] = {
    "Turned 90 degrees": lambda image: np.rot90(image),
    "Brighter by 20 greys": exposure(1, 20),
    "Darker by 20 greys": exposure(1, -20),
    "20% less contrast": exposure(0.8, 0),
    "Strong noise": noise(8),
    "Strong blur": blur(2),
    "Strong JPEG compression": jpeg(50),
}
"""Changes the model never trains on, kept for the test."""
