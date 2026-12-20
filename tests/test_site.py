"""The site: its arithmetic against the package, and the page in a real browser."""

import functools
import json
import os
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from conftest import IMAGES, ROOT
from mammodensity.dataset import load_image
from mammodensity.model import DensityModel

CHANNEL = os.environ.get("BROWSER_CHANNEL", "msedge" if sys.platform == "win32" else "chrome")
RUN_IN_NODE = """
import { readFileSync } from 'node:fs';
import { predict } from './web/js/model.js';
const model = JSON.parse(readFileSync('web/data/model.json'));
const patches = JSON.parse(readFileSync(0));
const size = model.patchSize;
console.log(JSON.stringify(patches.map(pixels =>
  predict(model, { pixels: Uint8Array.from(pixels), width: size, height: size }))));
"""


def test_browser_code_gives_the_same_numbers_as_python():
    paths = sorted(IMAGES.glob("*/*.png"))[::13]
    noise = np.random.default_rng(1).integers(0, 256, (128, 128))
    patches = [load_image(p) for p in paths] + [noise, np.zeros((128, 128), dtype=int)]
    result = subprocess.run(
        ["node", "--input-type=module", "-e", RUN_IN_NODE],
        input=json.dumps([p.ravel().tolist() for p in patches]),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    model = DensityModel.load()
    for patch, answer in zip(patches, json.loads(result.stdout), strict=True):
        ours = model.predict(patch)
        np.testing.assert_allclose(answer["probabilities"], ours.probabilities, atol=1e-9)
        assert answer["outOfRange"] == ours.out_of_range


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
    page = browser.new_page(viewport={"width": width, "height": height})
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(address)
    expect(page.locator("#result")).to_be_visible()
    yield page
    page.close()
    assert problems == []


def shown(page):
    return [int(t.rstrip("%")) for t in page.locator("#probabilities b").all_inner_texts()]


def test_opens_with_an_answer_and_the_report(page):
    expect(page.locator("#votes")).to_contain_text("10 times without the exam")
    expect(page.locator("#tiles .panel")).to_have_count(4)
    expect(page.locator("#confusion tbody td")).to_have_count(16)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_a_file_gets_the_answer_of_the_package(page):
    path = IMAGES / "4" / "p_g_left_mlo(60).png"
    page.set_input_files("#file", path)
    expect(page.locator("#source")).to_contain_text("from your device")
    expect(page.locator("#held-out")).to_be_hidden()
    expected = DensityModel.load().predict(load_image(path)).probabilities * 100
    assert shown(page) == pytest.approx(expected, abs=0.51)


def test_refuses_what_it_cannot_read_and_goes_on(page, tmp_path):
    Image.new("L", (300, 200)).save(tmp_path / "big.png")
    (tmp_path / "text.png").write_text("not an image")
    for name, message in (("big.png", "300\u00d7200"), ("text.png", "could not be read")):
        page.set_input_files("#file", tmp_path / name)
        expect(page.locator("#error")).to_contain_text(message)
        expect(page.locator("#result")).to_be_hidden()
    page.get_by_role("button", name="Class IV").click()
    page.locator("#gallery button").nth(1).click()
    expect(page.locator("#source")).to_contain_text("density IV")
    expect(page.locator("#error")).to_be_empty()


def test_distance_changes_the_texture(page):
    before = page.locator("#descriptors").inner_text()
    page.select_option("#distance", "16")
    assert page.locator("#descriptors").inner_text() != before
