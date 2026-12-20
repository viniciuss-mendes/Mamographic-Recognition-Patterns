import { fetchExam, parseExam } from './collection.js';
import { create, fillTable, find, load, percent } from './dom.js';
import { paintGrey, paintMatrix, readPatch } from './image.js';
import { isOutside, predict } from './model.js';
import { ANGLES, cooccurrence, pixelOffset, quantise } from './texture.js';

const DESCRIPTIONS = ['Almost entirely fat', 'Scattered dense areas', 'Mostly dense, uneven', 'Extremely dense'];
const DIRECTIONS = { 0: 'Across', 45: 'Diagonal, down right', 90: 'Down', 135: 'Diagonal, down left' };
const MAX_VIEWS = 4;

/** What is on screen: where the exam came from, its views and the answer. */
let shown = null;
let selected = 0;
/** Grows with each request, so a slow download cannot replace a newer choice. */
let request = 0;

const collection = await load('data/models.json', 'The model could not be loaded. Reload the page.')
  .then(response => response.json())
  .catch(error => {
    find('#error').textContent = error.message;
    throw error;
  });
const exams = Object.keys(collection.foldOfExam);
const { levels, distances } = collection.final.features;

async function analyse(source) {
  const mine = ++request;
  find('#error').textContent = '';
  find('#workspace').ariaBusy = 'true';
  try {
    const views = await source.open();
    for (const view of views) view.patch = await readPatch(view.blob);
    if (mine !== request) return;
    const answer = predict(collection, source.model, views.map(view => view.patch));
    shown = { source, views, answer };
    selected = 0;
    showSource();
    showViews();
    showAnswer();
    showSelected();
    find('#workspace').hidden = false;
  } catch (error) {
    if (mine === request) find('#error').textContent = error.message;
  } finally {
    if (mine === request) find('#workspace').ariaBusy = 'false';
  }
}

/** The exams of the collection are answered by the model that was trained without them. */
function analyseExam(id) {
  return analyse({
    exam: id,
    label: collection.classes[parseExam(id).density - 1],
    model: collection.folds[collection.foldOfExam[id]],
    note: 'Answered by a model trained without this exam.',
    open: () => fetchExam(id),
  });
}

function analyseFiles(files) {
  if (!files.length) return;
  if (files.length > MAX_VIEWS) {
    find('#error').textContent = `An exam has up to ${MAX_VIEWS} images, and you chose ${files.length}.`;
    return;
  }
  analyse({
    exam: null,
    model: collection.final,
    note: 'Read in this page. Your images were not sent anywhere.',
    open: async () =>
      files.map((file, i) => ({ short: `Image ${i + 1}`, name: file.name, file: file.name, blob: file })),
  });
}

function showSource() {
  const { exam } = shown.source;
  find('#browse').hidden = !exam;
  find('#back').hidden = Boolean(exam);
  history.replaceState(null, '', exam ? `#${exam}` : location.pathname);
  if (!exam) return;
  find('#exam').value = exam;
  find('#previous').disabled = exam === exams[0];
  find('#next').disabled = exam === exams.at(-1);
}

function showViews() {
  find('#views').replaceChildren(
    ...shown.views.map(({ patch, short, name }, i) => {
      const { probabilities } = shown.answer.views[i];
      const best = probabilities.indexOf(Math.max(...probabilities));
      const canvas = create('canvas', { width: patch.width, height: patch.height });
      paintGrey(canvas, patch.pixels);
      const button = create(
        'button',
        { type: 'button', title: name },
        canvas,
        create('span', {}, short),
        create('span', {}, `${collection.classes[best]} ${percent(probabilities[best])}`),
      );
      button.ariaLabel = `${name}. Alone, density ${collection.classes[best]}`;
      button.onclick = () => {
        selected = i;
        showSelected();
      };
      return button;
    }),
  );
}

function showAnswer() {
  const { source, answer, views } = shown;
  const { classes } = collection;
  find('#answer').textContent = `Density ${classes[answer.best]}`;
  find('#scale').replaceChildren(
    ...answer.probabilities.map((share, k) => {
      const bar = create('i');
      bar.style.width = `${share * 100}%`;
      const row = create(
        'li',
        {},
        create('b', {}, classes[k]),
        create('span', {}, DESCRIPTIONS[k]),
        create('span', { className: 'number' }, percent(share)),
        create('span', { className: 'bar' }, bar),
      );
      row.classList.toggle('plausible', answer.plausible.includes(classes[k]));
      return row;
    }),
  );
  find('#plausible').textContent = answer.plausible.join(' or ');
  find('#reference-row').hidden = !source.exam;
  find('#reference').textContent = source.label ?? '';
  find('#read').textContent = views.length === 1 ? '1 image' : `${views.length} images, averaged`;
  find('#note').textContent = source.note;
  find('#warning').hidden = !answer.outOfRange.length;
  find('#warning').textContent =
    `${answer.outOfRange.length} of the ${collection.featureNames.length} measures fall outside ` +
    'what the model was trained on. Do not trust this answer.';
}

function showSelected() {
  const view = shown.views[selected];
  [...find('#views').children].forEach((button, i) => (button.ariaPressed = String(i === selected)));
  find('#view-name').textContent = view.name;
  showPatch();
  showMatrix();
  showContributions();
  showMeasures();
}

function showPatch() {
  const { pixels } = shown.views[selected].patch;
  const values = find('#reduced').checked
    ? Array.from(quantise(pixels, levels), value => (value * 255) / (levels - 1))
    : pixels;
  paintGrey(find('#patch'), values);
}

function showMatrix() {
  const { pixels, width, height } = shown.views[selected].patch;
  const offset = pixelOffset(Number(find('#distance').value), Number(find('#angle').value));
  paintMatrix(find('#matrix'), cooccurrence(quantise(pixels, levels), width, height, offset, levels));
}

function showContributions() {
  const { best, views } = shown.answer;
  const rows = Object.entries(views[selected].contributions).map(([group, values]) => [group, values[best]]);
  const widest = Math.max(...rows.map(([, value]) => Math.abs(value)));
  find('#weighed').textContent = collection.classes[best];
  find('#contributions').replaceChildren(
    ...rows.map(([group, value]) => {
      const bar = create('i', { className: value < 0 ? 'against' : 'for' });
      bar.style.width = `${(Math.abs(value) / widest) * 50}%`;
      return create(
        'li',
        {},
        create('span', {}, group),
        create('span', { className: 'number' }, `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(2)}`),
        create('span', { className: 'balance' }, bar),
      );
    }),
  );
}

function showMeasures() {
  const { model } = shown.source;
  const { features } = shown.answer.views[selected];
  const write = value => value.toFixed(3);
  fillTable(
    find('#measures'),
    ['Measure', 'Family', 'Value', 'Range in training'],
    features.map((value, i) => [
      collection.featureNames[i],
      collection.featureGroups[i],
      write(value) + (isOutside(model, value, i) ? ' (outside)' : ''),
      `${write(model.minimum[i])} to ${write(model.maximum[i])}`,
    ]),
  );
}

function saveResult() {
  const { source, views, answer } = shown;
  const byClass = values => Object.fromEntries(collection.classes.map((name, k) => [name, values[k]]));
  const result = {
    notice: collection.notice,
    exam: source.exam,
    class: collection.classes[answer.best],
    plausible: answer.plausible,
    probabilities: byClass(answer.probabilities),
    outOfRange: answer.outOfRange,
    views: views.map(({ file }, i) => ({
      file,
      probabilities: byClass(answer.views[i].probabilities),
      features: Object.fromEntries(
        collection.featureNames.map((name, f) => [name, answer.views[i].features[f]]),
      ),
    })),
  };
  const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
  const link = create('a', {
    href: URL.createObjectURL(blob),
    download: source.exam ? `density-exam-${source.exam}.json` : 'density-result.json',
  });
  link.click();
  URL.revokeObjectURL(link.href);
}

const step = by => analyseExam(exams[exams.indexOf(find('#exam').value) + by]);

find('#exam').append(
  ...collection.classes.map((name, k) =>
    create(
      'optgroup',
      { label: `Density ${name}` },
      ...exams
        .filter(id => parseExam(id).density === k + 1)
        .map(id => new Option(`${name}, exam ${parseExam(id).number}`, id)),
    ),
  ),
);
find('#distance').append(...distances.map(d => new Option(d === 1 ? '1 pixel' : `${d} pixels`, d)));
find('#angle').append(...ANGLES.map(angle => new Option(DIRECTIONS[angle], angle)));

find('#exam').onchange = event => analyseExam(event.target.value);
find('#previous').onclick = () => step(-1);
find('#next').onclick = () => step(1);
find('#back').onclick = () => analyseExam(find('#exam').value);
find('#files').onchange = event => {
  analyseFiles([...event.target.files]);
  event.target.value = ''; // Lets the same file be chosen again.
};
document.ondragover = event => event.preventDefault();
document.ondrop = event => {
  event.preventDefault();
  analyseFiles([...event.dataTransfer.files]);
};
find('#reduced').onchange = showPatch;
find('#distance').onchange = showMatrix;
find('#angle').onchange = showMatrix;
find('#save').onclick = saveResult;

const asked = location.hash.slice(1);
analyseExam(exams.includes(asked) ? asked : exams[0]);
