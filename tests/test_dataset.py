from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import IMAGES, ROOT
from mammodensity.dataset import VIEWS, list_samples, load_image, parse_name
from mammodensity.legacy import load_legacy


def test_every_exam_has_one_class_and_four_views():
    exams = defaultdict(list)
    for sample in list_samples(IMAGES):
        exams[sample.exam].append(sample)
    assert len(exams) == 100
    for samples in exams.values():
        assert sorted(s.view for s in samples) == sorted(VIEWS)
        assert len({s.density for s in samples}) == 1


def test_original_table_is_in_the_order_of_the_images():
    _, labels = load_legacy(ROOT / "data" / "legacy_features.csv")
    assert labels.tolist() == [s.density for s in list_samples(IMAGES)]


@pytest.mark.parametrize("name", ["1/scan.png", "2/p_d_left_cc(12).png", "1/p_x_left_cc(12).png"])
def test_refuses_files_that_would_be_mislabelled(name):
    with pytest.raises(ValueError):
        parse_name(Path(name))


def test_refuses_16_bit_images(tmp_path):
    path = tmp_path / "deep.png"
    Image.fromarray(np.full((128, 128), 40_000, dtype=np.uint16)).save(path)
    with pytest.raises(ValueError, match="8-bit"):
        load_image(path)
