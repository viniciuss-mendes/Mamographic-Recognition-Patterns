import csv
import json

import pytest

from conftest import IMAGES
from mammodensity.cli import main
from mammodensity.dataset import VIEWS

PATCH = str(IMAGES / "1" / "p_d_left_cc(12).png")


def test_predict(capsys):
    assert main(["predict", PATCH, "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    (result,) = output["results"]
    assert "Not a medical device" in output["notice"]
    assert result["class"] == "I" and "I" in result["plausible"]
    assert sum(result["probabilities"].values()) == pytest.approx(1)


def test_predict_reads_the_views_of_an_exam_together(capsys):
    views = [str(IMAGES / "1" / f"p_d_{view}(12).png") for view in VIEWS]
    assert main(["predict", "--exam", *views]) == 0
    output = capsys.readouterr().out
    assert output.count("density") == 1
    assert "plausible with 90% confidence: I\n" in output
    assert main(["predict", "--exam", *views, PATCH]) == 1


def test_bad_input_is_an_error_without_a_traceback(tmp_path, capsys):
    text = tmp_path / "notes.png"
    text.write_text("not an image")
    for path in (text, tmp_path / "missing.png"):
        assert main(["predict", str(path)]) == 1
        assert capsys.readouterr().err.startswith("error: ")


def test_extract_writes_one_row_per_patch(tmp_path):
    out = tmp_path / "features.csv"
    assert main(["extract", "--data", str(IMAGES), "--out", str(out), "--jobs", "4"]) == 0
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 400
    assert rows[0]["density"] == "1" and "contrast_d1" in rows[0]
