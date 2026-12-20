import json

import numpy as np
import pytest

from conftest import IMAGES, ROOT
from mammodensity.dataset import load_image
from mammodensity.features import FeatureConfig
from mammodensity.model import DensityModel, build_search


@pytest.fixture(scope="module")
def trained(data):
    return DensityModel.train(data, FeatureConfig())


def test_answers_as_scikit_learn_does(data, trained):
    search = build_search(data.labels, data.exams, data.features).fit(data.features, data.labels)
    ours = [trained.predict_features(row).probabilities for row in data.features]
    np.testing.assert_allclose(ours, search.predict_proba(data.features), atol=1e-12)


def test_shipped_model_is_the_one_the_code_trains(trained):
    shipped = DensityModel.load()
    assert shipped.alpha == trained.alpha
    np.testing.assert_allclose(shipped.coefficients, trained.coefficients, atol=1e-5)
    np.testing.assert_allclose(shipped.intercepts, trained.intercepts, atol=1e-5)


def test_site_and_package_ship_the_same_model():
    site = (ROOT / "web" / "data" / "model.json").read_text("utf-8")
    assert json.loads(site) == DensityModel.load().to_json()


def test_only_accepts_the_size_it_was_trained_on():
    with pytest.raises(ValueError, match="256x128"):
        DensityModel.load().predict(np.zeros((128, 256), dtype=np.uint8))


def test_warns_about_images_unlike_the_training_ones():
    model = DensityModel.load()
    noise = np.random.default_rng(0).integers(0, 256, (128, 128), dtype=np.uint8)
    assert len(model.predict(noise).out_of_range) > 10
    assert not model.predict(load_image(IMAGES / "1" / "p_d_left_cc(12).png")).out_of_range
