# Mammographic density from texture

[![CI](https://github.com/viniciuss-mendes/Mamographic-Recognition-Patterns/actions/workflows/ci.yml/badge.svg)](https://github.com/viniciuss-mendes/Mamographic-Recognition-Patterns/actions/workflows/ci.yml)

Can the texture of a small piece of a mammogram tell how dense the breast is? This study measures 400
patches, answers for whole exams in the four BI-RADS density classes, and shows how far each answer can be
trusted.

**[Open the site](https://viniciuss-mendes.github.io/Mamographic-Recognition-Patterns/)**. Nothing to
install, and the images you open never leave your device.

> Academic study. Not a medical device, and not for diagnosis.

![The four views of an exam, the probability of each density class and the classes that are still plausible](docs/analyse.png)

## Results

| | Original (2022), one patch | Now, one patch | Now, whole exam |
| --- | --- | --- | --- |
| Right class, of four | 61% (57 to 66) | 66% (62 to 71) | **80%** (73 to 86) |
| Right or one class away | 92% | 94% | 98% |
| Dense (III, IV) or not (I, II) | 83% | 87% | 94% |

In brackets, 95% intervals. Guessing gives 25%. With one patch the gain over the original is 5.0 points, with
an interval from 1.5 to 8.4.

- **Radiologists do not always agree either.** The agreement of the model with the collection is 0.73
  (Cohen's kappa, exams). Between pairs of radiologists, studies found averages of
  [0.54](https://doi.org/10.1016/j.breast.2004.12.004) and [0.46](https://doi.org/10.1111/tbj.12443). Images
  and class balance differ, so this gives a scale, not a contest.
- **It knows when it is not sure.** It lists every class that is still plausible. The list holds the right one
  in 91% of the exams, and comes down to a single class in 68%.
- **III and IV are the hard ones.** 30% of the exams of class IV are answered as III.
- **It stands moderate noise and blur, not strong ones.** Under noise, patches went from 37% to 66% right by
  training on altered copies too, at the price of 1.8 points on untouched ones. Strong blur still brings it
  down to 36%.
- **One split proves little.** The original study reported a single random split, with 63% right. Over 1,000
  splits, the same classifier goes from 48% to 74%.

![Accuracy with intervals, agreement next to that of radiologists, and the confusion matrix](docs/results.png)

## How it works

1. Each patch becomes 68 numbers: Haralick texture at five distances, local binary patterns with three radii,
   and brightness.
2. A logistic regression turns them into a probability for each class. Being linear, it can be taken apart, and
   the site shows what weighed in each answer.
3. The views of an exam are averaged, and conformal prediction marks the plausible classes.

Each exam has four patches. If some were used for training and others for testing, the model could recognise
the person instead of the density. So every exam stays whole on one side, in 10 rounds of 5-fold
cross-validation, with the penalty chosen inside the training part only. On the site, each exam of the
collection is answered by a model that never saw it.

The [Method page](https://viniciuss-mendes.github.io/Mamographic-Recognition-Patterns/method.html) has the
details and the references.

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
| `uv run mammodensity predict FILE...` | Classifies patches of 128×128 pixels. `--exam` gives one answer for up to four views, and `--json` is for other programs |
| `uv run mammodensity features FILE` | Shows the descriptors of a patch |
| `uv run mammodensity extract` | Writes the descriptors of every patch as CSV |
| `uv run mammodensity train` | Trains and exports the models |
| `uv run mammodensity evaluate --jobs 4` | Measures everything again, in about 15 minutes |
| `uv run pytest` | Runs the tests |
| `uv run python -m http.server` | Serves the site at <http://localhost:8000/web/> |

## How it is organised

```text
src/mammodensity/
  glcm.py, lbp.py    co-occurrence matrices and local binary patterns
  features.py        a patch to 68 numbers
  alterations.py     noise, blur and exposure, to train and to test
  dataset.py         reads the patches and recovers the exams
  model.py           logistic regression, exported as JSON
  uncertainty.py     plausible classes and calibration
  evaluate.py        cross-validation and every number quoted here
  legacy.py          the original classifier, to compare with
web/                 the site, in plain JavaScript, without a build step
data/                the patches, and the descriptors of the original study
```

- **The models are JSON files** with weights that Python and the browser both read. There is no server.
- **The site does the arithmetic by itself.** The tests run the same exams through both versions and fail if a
  probability differs by more than a billionth.
- **The numbers on the site are not typed by hand.** It shows the report that `evaluate` writes.
- **The descriptors are checked against scikit-image.**

## Known limits

- It reads a patch, not a whole mammogram, and was not tested on images from other equipment.
- The exams were recovered from the file names. Patches with the same number are more alike than chance
  allows (p < 0.001), but there were no original records to confirm it.
- The features were chosen while looking at the same 400 patches, so the result may be slightly optimistic.

## About the images

The patches were provided by the professor of the course for which the original study was made. Their size and
classes match the mammography patches of the IRMA project (RWTH Aachen University), but this was not
confirmed. The licence of this repository covers the code only, **not the images**. If you hold rights over
them, please open an issue.

## History and credits

The original study, from 2022, was made by [Vinicius Silva Mendes](https://github.com/viniciuss-mendes) and
[Lucas Bottrel](https://github.com/lucasbottrel) as a desktop program with a support vector machine. It is in
the [first commit](https://github.com/viniciuss-mendes/Mamographic-Recognition-Patterns/tree/8f409a5).
Vinicius rewrote it in 2026. Among the problems fixed:

- The first patch was lost, taken for the header of the table
- Each descriptor was read in one direction only, although up to 96 were computed
- The number shown as specificity was another one, worked out from the accuracy
- It no longer ran with current versions of scikit-learn

The texture descriptors are the work of Robert Haralick, K. Shanmugam and Its'hak Dinstein (1973), and the
local binary patterns of Timo Ojala, Matti Pietikäinen and Topi Mäenpää (2002).

## License

[MIT](LICENSE), for the code only. The IBM Plex Sans font has [its own](web/fonts/OFL.txt)
