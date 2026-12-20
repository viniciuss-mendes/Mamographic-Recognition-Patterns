"""The site: its arithmetic against the package, and the page in a real browser."""

import functools
import json
import os
import re
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from conftest import IMAGES, ROOT
from mammodensity.dataset import VIEWS, load_image
from mammodensity.features import extract
from mammodensity.model import DensityModel

CHANNEL = os.environ.get("BROWSER_CHANNEL", "msedge" if sys.platform == "win32" else "chrome")
RUN_IN_NODE = """
import { readFileSync } from 'node:fs';
import { predict } from './web/js/model.js';
const collection = JSON.parse(readFileSync('web/data/models.json'));
const size = collection.patchSize;
console.log(JSON.stringify(JSON.parse(readFileSync(0)).map(exam =>
  predict(collection, collection.final,
    exam.map(pixels => ({ pixels: Uint8Array.from(pixels), width: size, height: size }))))));
"""


def test_browser_code_gives_the_same_numbers_as_python():
    patches = [load_image(p) for p in sorted(IMAGES.glob("*/*.png"))[::13]]
    noise = np.random.default_rng(1).integers(0, 256, (128, 128))
    cases = [patches[i : i + 1 + i % 4] for i in range(0, len(patches), 4)]
    cases += [[noise], [np.zeros((128, 128), dtype=int)]]
    result = subprocess.run(
        ["node", "--input-type=module", "-e", RUN_IN_NODE],
        input=json.dumps([[p.ravel().tolist() for p in case] for case in cases]),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    model = DensityModel.load()
    for case, theirs in zip(cases, json.loads(result.stdout), strict=True):
        ours = model.predict(*case)
        np.testing.assert_allclose(theirs["probabilities"], ours.probabilities, atol=1e-9)
        assert theirs["plausible"] == ours.plausible
        assert theirs["outOfRange"] == ours.out_of_range
        for patch, view in zip(case, theirs["views"], strict=True):
            features = extract(patch, model.config)
            np.testing.assert_allclose(view["features"], features, rtol=1e-9, atol=1e-9)
            for group, values in model.explain(features).items():
                np.testing.assert_allclose(view["contributions"][group], values, atol=1e-8)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=CHANNEL)
        yield browser
        browser.close()


@pytest.fixture(scope="module")
def address():
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(ROOT))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/web/"
    server.shutdown()


@pytest.fixture(params=[(1280, 900), (360, 740)], ids=["desktop", "phone"])
def page(browser, address, request):
    width, height = request.param
    page = browser.new_page(viewport={"width": width, "height": height}, base_url=address)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    page.close()
    assert problems == []


@pytest.fixture
def analyse(page):
    page.goto("./#4-060")
    expect(page.locator("#workspace")).to_have_attribute("aria-busy", "false")
    return page


def shares(page):
    return [int(t.rstrip("%")) for t in page.locator("#scale .number").all_inner_texts()]


def test_an_exam_is_answered_by_the_model_that_never_saw_it(analyse):
    site = json.loads((ROOT / "web" / "data" / "models.json").read_text("utf-8"))
    model = DensityModel.from_json(site["folds"][site["foldOfExam"]["4-060"]])
    expected = model.predict(*[load_image(IMAGES / "4" / f"p_g_{v}(60).png") for v in VIEWS])
    expect(analyse.locator("#answer")).to_have_text(f"Density {expected.label}")
    expect(analyse.locator("#plausible")).to_have_text(" or ".join(expected.plausible))
    expect(analyse.locator("#reference")).to_have_text("IV")
    assert shares(analyse) == pytest.approx(expected.probabilities * 100, abs=0.51)


def test_goes_through_the_collection(analyse):
    analyse.get_by_role("button", name="Previous").click()
    expect(analyse).to_have_url(re.compile("#4-048$"))
    analyse.get_by_label("Exam").select_option("1-012")
    expect(analyse.locator("#answer")).to_have_text("Density I")
    expect(analyse.get_by_role("button", name="Previous")).to_be_disabled()


def test_a_view_can_be_looked_at_closely(analyse):
    expect(analyse.locator("#view-name")).to_have_text("right breast, CC")
    measures = analyse.locator("#measures").text_content()
    analyse.locator("#views button").nth(3).click()
    expect(analyse.locator("#view-name")).to_have_text("left breast, MLO")
    assert analyse.locator("#measures").text_content() != measures
    expect(analyse.locator("#measures tbody tr")).to_have_count(68)
    expect(analyse.locator("#contributions li")).to_have_count(4)

    paint = "document.querySelector('#matrix').toDataURL()"
    before = analyse.evaluate(paint)
    analyse.get_by_label("Distance").select_option("16")
    assert analyse.evaluate(paint) != before


def test_own_images_get_the_answer_of_the_package(analyse):
    paths = [IMAGES / "3" / f"p_f_{view}(120).png" for view in VIEWS[:2]]
    analyse.set_input_files("#files", paths)
    expect(analyse.locator("#note")).to_contain_text("not sent anywhere")
    expect(analyse.locator("#reference-row")).to_be_hidden()
    expect(analyse.locator("#views button")).to_have_count(2)
    expected = DensityModel.load().predict(*map(load_image, paths))
    assert shares(analyse) == pytest.approx(expected.probabilities * 100, abs=0.51)

    with analyse.expect_download() as download:
        analyse.get_by_role("button", name="Save result").click()
    saved = json.loads(download.value.path().read_text("utf-8"))
    assert saved["class"] == expected.label
    assert [view["file"] for view in saved["views"]] == [path.name for path in paths]

    analyse.get_by_role("button", name="Back to the collection").click()
    expect(analyse.locator("#reference")).to_have_text("IV")


def test_refuses_what_it_cannot_read_and_keeps_the_last_answer(analyse, tmp_path):
    Image.new("L", (300, 200)).save(tmp_path / "big.png")
    (tmp_path / "text.png").write_text("not an image")
    patch = IMAGES / "1" / "p_d_left_cc(12).png"
    cases = (
        ([tmp_path / "big.png"], "300\u00d7200"),
        ([tmp_path / "text.png"], "could not be read"),
        ([patch] * 5, "up to 4 images"),
    )
    for files, message in cases:
        analyse.set_input_files("#files", files)
        expect(analyse.locator("#error")).to_contain_text(message)
        expect(analyse.locator("#reference")).to_have_text("IV")
    analyse.set_input_files("#files", patch)
    expect(analyse.locator("#read")).to_have_text("1 image")
    expect(analyse.locator("#error")).to_be_empty()


def test_results_show_the_report(page):
    report = json.loads((ROOT / "web" / "data" / "evaluation.json").read_text("utf-8"))
    page.goto("results.html")
    accuracy = f"{report['current']['perExam']['accuracy']:.0%}"
    expect(page.locator("#accuracy-text")).to_contain_text(accuracy)
    expect(page.locator("#robustness-chart .line")).to_have_count(len(report["robustness"]) + 1)
    expect(page.locator("#confusion td")).to_have_count(16)
    by_exam = page.locator("#confusion").inner_text()
    page.get_by_label("Count").select_option("patches")
    assert page.locator("#confusion").inner_text() != by_exam


@pytest.mark.parametrize("path", ["./", "results.html", "method.html"])
def test_pages_fit_the_screen_and_ask_nothing_from_other_sites(page, address, path):
    asked = []
    page.on("request", lambda request: asked.append(request.url))
    page.goto(path)
    page.wait_for_load_state("networkidle")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert all(url.startswith((address.removesuffix("web/"), "data:")) for url in asked)
    expect(page.locator("nav [aria-current=page]")).to_have_count(1)


def test_theme_follows_the_system_and_then_the_choice(page):
    theme = page.locator("html")
    page.emulate_media(color_scheme="dark")
    page.goto("method.html")
    expect(theme).to_have_attribute("data-theme", "dark")
    page.get_by_role("button", name="Light theme").click()
    expect(theme).to_have_attribute("data-theme", "light")
    page.goto("results.html")
    expect(theme).to_have_attribute("data-theme", "light")
    expect(page.get_by_role("button", name="Dark theme")).to_be_visible()
