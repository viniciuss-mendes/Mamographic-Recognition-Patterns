import numpy as np
import pytest
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from conftest import IMAGES
from mammodensity.dataset import load_image
from mammodensity.features import FeatureConfig, extract, intensity_features
from mammodensity.glcm import ANGLES_DEG, cooccurrence, describe, pixel_offset, quantise
from mammodensity.lbp import BINS, pattern_histogram

PATCH = IMAGES / "3" / "p_f_right_mlo(120).png"


def test_counts_neighbours_in_both_directions():
    image = np.array([[0, 0, 1], [0, 1, 1]])
    across = cooccurrence(image, (0, 1), 2)
    assert across.tolist() == [[2 / 8, 2 / 8], [2 / 8, 2 / 8]]


@pytest.mark.parametrize("distance", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("angle", ANGLES_DEG)
def test_agrees_with_scikit_image(distance, angle):
    image = quantise(load_image(PATCH), 32)
    ours = cooccurrence(image, pixel_offset(distance, angle), 32)
    # scikit-image measures the angle the other way round.
    reference = graycomatrix(
        image.astype(np.uint8), [distance], [np.deg2rad(angle)], 32, symmetric=True, normed=True
    )
    np.testing.assert_allclose(ours, reference[:, :, 0, 0], atol=1e-15)

    names = ["contrast", "dissimilarity", "homogeneity", "energy", "entropy", "correlation"]
    expected = np.array([graycoprops(reference, name)[0, 0] for name in names])
    expected[4] /= np.log(2)  # nats to bits
    np.testing.assert_allclose(describe(ours), expected, rtol=1e-9)


@pytest.mark.parametrize("radius", [1, 2, 4])
def test_patterns_agree_with_scikit_image(radius):
    # Every grey is different, as the two versions settle ties in another way.
    image = np.random.default_rng(0).permutation(128 * 128).reshape(128, 128)
    inner = local_binary_pattern(image, 8, radius, "uniform")[radius:-radius, radius:-radius]
    expected = np.bincount(inner.astype(int).ravel(), minlength=BINS) / inner.size
    np.testing.assert_allclose(pattern_histogram(image, radius), expected, atol=2e-3)


def test_patterns_of_simple_images():
    assert pattern_histogram(np.full((9, 9), 7), 1).tolist() == [0] * 8 + [1, 0]
    spot = np.zeros((3, 3), dtype=int)
    spot[1, 1] = 9
    assert pattern_histogram(spot, 1).tolist() == [1] + [0] * 9
    with pytest.raises(ValueError, match="too small"):
        pattern_histogram(spot, 2)


def test_flat_patch_has_no_texture():
    flat = np.full((128, 128), 90, dtype=np.uint8)
    contrast, dissimilarity, homogeneity, energy, entropy, correlation = describe(
        cooccurrence(quantise(flat, 32), (0, 1), 32)
    )
    assert (contrast, dissimilarity, entropy) == (0, 0, 0)
    assert (homogeneity, energy, correlation) == (1, 1, 1)
    assert np.isfinite(extract(flat, FeatureConfig())).all()


def test_grey_bins_are_equal_and_fixed():
    bins = quantise(np.arange(256).reshape(16, 16), 32)
    assert np.bincount(bins.ravel()).tolist() == [8] * 32


def test_intensity_statistics():
    mean, std, skewness, *percentiles = intensity_features(np.array([[0, 10], [20, 30]]))
    assert (mean, skewness) == (15, 0)
    assert std == pytest.approx(np.sqrt(125))
    assert percentiles == pytest.approx([1.5, 7.5, 15, 22.5, 28.5])


def test_names_match_the_vector():
    for config in (
        FeatureConfig(),
        FeatureConfig(distances=()),
        FeatureConfig(radii=(), intensity=False),
    ):
        count = len(extract(load_image(PATCH), config))
        assert count == len(config.names) == len(config.groups)
    with pytest.raises(ValueError):
        FeatureConfig(distances=(), radii=(), intensity=False)
