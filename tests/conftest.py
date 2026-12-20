from pathlib import Path

import pytest

from mammodensity.dataset import Dataset, load_dataset

ROOT = Path(__file__).parents[1]
IMAGES = ROOT / "data" / "images"


@pytest.fixture(scope="session")
def data() -> Dataset:
    return load_dataset(IMAGES, jobs=4)
