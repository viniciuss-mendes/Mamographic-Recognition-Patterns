import numpy as np
import pytest

from conftest import IMAGES
from mammodensity.alterations import TRAINING, UNSEEN, alter, exposure, noise
from mammodensity.dataset import load_image
from mammodensity.features import FeatureConfig, extract

PATCH = load_image(IMAGES / "3" / "p_f_right_mlo(120).png")


@pytest.mark.parametrize("name", [*TRAINING, *UNSEEN])
def test_changes_the_patch_but_not_its_format(name):
    changed = alter(PATCH, (TRAINING | UNSEEN)[name])
    assert changed.shape == PATCH.shape and changed.dtype == np.uint8
    assert (changed != PATCH).any()


def test_noise_is_repeatable():
    np.testing.assert_array_equal(alter(PATCH, noise(4)), alter(PATCH, noise(4)))


def test_greys_stop_at_the_ends_of_the_scale():
    assert alter(np.array([[250, 10]]), exposure(1, 20)).tolist() == [[255, 30]]


def test_turning_a_patch_changes_no_measure():
    config = FeatureConfig()
    np.testing.assert_allclose(
        extract(np.rot90(PATCH), config), extract(PATCH, config), rtol=1e-9, atol=1e-12
    )
