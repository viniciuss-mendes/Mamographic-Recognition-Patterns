"""Read the patches and recover which ones belong to the same exam.

File names look like ``p_d_left_cc(12).png``: a letter for the density class, the breast,
the projection and a case number. Every case number of a class appears exactly four times,
once per standard view, so (class, number) identifies an exam.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from mammodensity.features import FeatureConfig, extract
from mammodensity.glcm import FloatArray, IntImage

PATCH_SIZE = 128
CLASSES = (1, 2, 3, 4)
CLASS_LABELS = ("I", "II", "III", "IV")
VIEWS = ("left_cc", "left_mlo", "right_cc", "right_mlo")
CLASS_LETTERS = {"d": 1, "e": 2, "f": 3, "g": 4}
_NAME = re.compile(r"p_([defg])_(left|right)_(cc|mlo)\((\d+)\)\.png")


@dataclass(frozen=True)
class Sample:
    path: Path
    density: int
    view: str
    exam: str


@dataclass(frozen=True)
class Dataset:
    samples: list[Sample]
    features: FloatArray
    labels: NDArray[np.int64]
    exams: NDArray[np.str_]


def parse_name(path: Path) -> Sample:
    match = _NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected file name: {path.name}")
    letter, side, projection, number = match.groups()
    density = CLASS_LETTERS[letter]
    if path.parent.name != str(density):
        raise ValueError(f"{path.name} is filed under class {path.parent.name}, not {density}")
    return Sample(path, density, f"{side}_{projection}", f"{density}-{int(number):03d}")


def list_samples(root: Path) -> list[Sample]:
    """All samples, in the row order of ``legacy_features.csv``."""
    samples = [parse_name(p) for c in CLASSES for p in sorted((root / str(c)).glob("*.png"))]
    if not samples:
        raise FileNotFoundError(f"no patches found under {root}")
    return samples


def load_image(path: Path) -> IntImage:
    """Read an image as 8-bit grey. Deeper images are refused instead of silently clipped."""
    with Image.open(path) as image:
        if image.mode.startswith(("I", "F")):
            raise ValueError(f"{path.name}: only 8-bit images are supported, got {image.mode}")
        return np.asarray(image.convert("L"))


def load_dataset(root: Path, config: FeatureConfig | None = None) -> Dataset:
    config = config or FeatureConfig()
    samples = list_samples(root)
    return Dataset(
        samples=samples,
        features=np.array([extract(load_image(s.path), config) for s in samples]),
        labels=np.array([s.density for s in samples]),
        exams=np.array([s.exam for s in samples]),
    )
