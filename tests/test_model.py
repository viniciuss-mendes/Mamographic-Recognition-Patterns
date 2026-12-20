import json

import numpy as np
import pytest

from conftest import IMAGES, ROOT
from mammodensity.dataset import VIEWS, load_image
from mammodensity.features import FeatureConfig
from mammodensity.model import DensityModel, TrainedModels, exam_folds, fit_classifier

EXAM = [load_image(IMAGES / "3" / f"p_f_{view}(120).png") for view in VIEWS]


@pytest.fixture(scope="module")
def trained(data):
    return TrainedModels.train(data, FeatureConfig())


def test_answers_as_scikit_learn_does(data, trained):
    search = fit_classifier(data.variants, data.labels, data.exams)
    ours = [trained.final.probabilities(row) for row in data.features]
    np.testing.assert_allclose(ours, search.predict_proba(data.features), atol=1e-12)


def test_shipped_models_are_the_ones_the_code_trains(trained):
    site = json.loads((ROOT / "web" / "data" / "models.json").read_text("utf-8"))
    assert site["final"] == DensityModel.load().to_json()
    assert site["foldOfExam"] == trained.fold_of_exam
    shipped = [DensityModel.from_json(raw) for raw in (site["final"], *site["folds"])]
    for ours, theirs in zip((trained.final, *trained.folds), shipped, strict=True):
        assert ours.alpha == theirs.alpha
        np.testing.assert_allclose(ours.coefficients, theirs.coefficients, atol=1e-4)
        np.testing.assert_allclose(ours.intercepts, theirs.intercepts, atol=1e-4)
        assert ours.thresholds == pytest.approx(theirs.thresholds, abs=1e-4)


def test_exams_are_answered_by_a_model_that_never_saw_them(data, trained):
    for index, (train, _) in enumerate(exam_folds(data.labels, data.exams, seed=0)):
        answered = {exam for exam, fold in trained.fold_of_exam.items() if fold == index}
        assert answered and not answered & set(data.exams[train])
    assert set(trained.fold_of_exam) == set(data.exams)


def test_explanation_adds_up_to_the_answer(data):
    model = DensityModel.load()
    for row in data.features[::50]:
        total = sum(model.explain(row).values()) + model.intercepts
        scores = model.scores(row)
        np.testing.assert_allclose(total - total.mean(), scores - scores.mean(), atol=1e-9)


def test_exam_answer_is_the_average_of_its_views():
    model = DensityModel.load()
    views = [model.predict(image).probabilities for image in EXAM]
    np.testing.assert_allclose(model.predict(*EXAM).probabilities, np.mean(views, axis=0))


@pytest.mark.parametrize("count", [0, 5])
def test_an_exam_has_one_to_four_views(count):
    with pytest.raises(ValueError, match="1 to 4 views"):
        DensityModel.load().predict(*[EXAM[0]] * count)


def test_only_accepts_the_size_it_was_trained_on():
    with pytest.raises(ValueError, match="256x128"):
        DensityModel.load().predict(np.zeros((128, 256), dtype=np.uint8))


def test_warns_about_images_unlike_the_training_ones():
    model = DensityModel.load()
    noise = np.random.default_rng(0).integers(0, 256, (128, 128), dtype=np.uint8)
    assert len(model.predict(noise).out_of_range) > 10
    assert not model.predict(*EXAM).out_of_range
