# Mammographic density from texture

[![CI](https://github.com/viniciuss-mendes/Mamographic-Recognition-Patterns/actions/workflows/ci.yml/badge.svg)](https://github.com/viniciuss-mendes/Mamographic-Recognition-Patterns/actions/workflows/ci.yml)

Can the texture of a small piece of a mammogram tell how dense the breast is? This study measures
Haralick descriptors in 400 patches, classifies them in the four BI-RADS density classes, and shows how
far the answer can be trusted.

**[Try it in the browser](https://viniciuss-mendes.github.io/Mamographic-Recognition-Patterns/)**. Nothing
to install, and the images you open never leave your device.

> Academic study. Not a medical device, and not for diagnosis.

![A patch, its co-occurrence matrix with the descriptors, and the probability of each density class](docs/demo.png)

## Results

| | Original (2022) | Now |
| --- | --- | --- |
| Patches right, of four classes | 61% (57 to 66) | **66%** (61 to 71) |
| Exams right, when the four views answer together | not measured | **78%** (71 to 85) |
| Right or one class away | 92% | 94% |
| Dense (III, IV) or not (I, II) | 83% | 87% |

In brackets, 95% intervals. Guessing gives 25%. The gain of 4.9 points has an interval from 1.6 to 8.1.

- **Class I is the easy one,** with 89% right. Classes III and IV are often mistaken for each other.
- **Texture is not everything.** Texture alone gets 63%, plain brightness alone gets 64%, and both get 66%.
- **One split proves little.** The original study reported a single random split, with 63% right. Over 1,000
  splits, the same classifier goes from 48% to 74%.

![The confusion matrix, the new and the original classifier, and the accuracy of 1,000 random splits](docs/results.png)

## How it was measured

Each exam has four patches: left and right breast, in two views each. If some of them are used for training
and others for testing, the model may recognise the patient instead of the density. So every exam stays
whole on one side, in 10 rounds of 5-fold cross-validation, and the penalty of the model is chosen inside
the training part only. Intervals resample exams, not patches.

In this collection, mixing the exams turned out to change little: 66% either way. Only measuring could tell.

## Running it

It needs [uv](https://docs.astral.sh/uv/), which also installs Python. The tests also need
[Node.js](https://nodejs.org), and Chrome or, on Windows, Edge.

```bash
git clone https://github.com/viniciuss-mendes/Mamographic-Recognition-Patterns.git
cd Mamographic-Recognition-Patterns
uv run mammodensity predict "data/images/2/p_e_left_cc(12).png"
```

| Command | |
| --- | --- |
| `uv run mammodensity predict FILE...` | Classifies patches of 128×128 pixels. `--json` for other programs |
| `uv run mammodensity features FILE` | Shows the descriptors of a patch |
| `uv run mammodensity extract` | Writes the descriptors of every patch as CSV |
| `uv run mammodensity train` | Trains and exports the model |
| `uv run mammodensity evaluate --jobs 4` | Measures everything again, in about five minutes |
| `uv run pytest` | Runs the tests |
| `uv run python -m http.server` | Serves the site at <http://localhost:8000/web/> |

## How it is organised

```text
src/mammodensity/glcm.py       co-occurrence matrices and Haralick descriptors
src/mammodensity/features.py   a patch to 38 numbers: texture at five distances, and brightness
src/mammodensity/dataset.py    reads the patches and recovers the exams
src/mammodensity/model.py      logistic regression, exported as JSON
src/mammodensity/evaluate.py   cross-validation and every number quoted here
src/mammodensity/legacy.py     the original classifier, to compare with
web/                           the site, in plain JavaScript, without a build step
data/                          the patches, and the descriptors of the original study
```

- **The model is a JSON file** with weights that Python and the browser both read. There is no server.
- **The site computes the descriptors by itself.** The tests run the same patches through both versions and
  fail if a probability differs by more than a billionth.
- **The numbers on the site are not typed by hand.** It shows the report that `evaluate` writes.
- **It says when it does not know.** Images unlike the training ones get a warning, and other sizes are
  refused, as resizing would change the texture.
- **The descriptors are checked against scikit-image,** in every distance and direction.

## Known limits

- It reads a patch, not a whole mammogram, and was not tested on images from other equipment.
- The exams were recovered from the file names. Patches with the same number are more alike than chance
  allows (p < 0.001), but there were no original records to confirm it.
- The features were chosen while looking at the same 400 patches, so the result may be slightly optimistic.

## About the images

The patches came with the original coursework, without a record of their source. Their size and classes
match the mammography patches of the IRMA project (RWTH Aachen University), but this was not confirmed, and
neither were the terms of use. The licence of this repository covers the code only, **not the images**. If
you hold rights over them, please open an issue.

## History and credits

The original study, from 2022, was made by [Vinicius Silva Mendes](https://github.com/viniciuss-mendes) and
[Lucas Bottrel](https://github.com/lucasbottrel) as a desktop program with a support vector machine. It is in
the [first commit](https://github.com/viniciuss-mendes/Mamographic-Recognition-Patterns/tree/8f409a5).
Vinicius rewrote it in 2026. Among the problems fixed:

- The first patch was lost, taken for the header of the table
- Each descriptor was read in one direction only, although up to 96 were computed
- The number shown as specificity was another one, worked out from the accuracy
- It no longer ran with current versions of scikit-learn

The descriptors are the work of Robert Haralick, K. Shanmugam and Its'hak Dinstein (1973).

## License

[MIT](LICENSE), for the code only
