import { create, find } from './dom.js';
import { paintGrey, paintMatrix, readPatch } from './image.js';
import { predict } from './model.js';
import { showReport } from './report.js';
import { ANGLES, DESCRIPTORS, cooccurrence, describe, pixelOffset, quantise } from './texture.js';

// The patches are read from the repository, so that the site does not publish another copy.
const IMAGES = ['localhost', '127.0.0.1'].includes(location.hostname)
  ? '../data/images/'
  : 'https://raw.githubusercontent.com/viniciuss-mendes/Mamographic-Recognition-Patterns/main/data/images/';
const SHOWN = 12;
const DIRECTIONS = { 0: 'Across', 45: 'Diagonal ↘', 90: 'Down', 135: 'Diagonal ↙' };

async function load(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error('The patch could not be loaded.');
  return response;
}

const [model, report] = await Promise.all(
  ['data/model.json', 'data/evaluation.json'].map(async path => (await load(path)).json()),
);
const names = Object.keys(report.votes);

let density = 1;
let page = 0;
let patch = null;
/** Grows with each choice, so a slow download cannot replace a newer one. */
let choice = 0;

function showGallery() {
  for (const [i, button] of [...find('#classes').children].entries()) {
    button.ariaPressed = String(i + 1 === density);
  }
  const all = names.filter(name => name.startsWith(`${density}/`));
  // The patches of an exam are far apart in the list, so steps of 7 mix exams and views.
  const shown = Array.from({ length: SHOWN }, (_, i) => all[((page * SHOWN + i) * 7) % all.length]);
  find('#gallery').replaceChildren(
    ...shown.map(name => {
      const image = create('img', { src: address(name), alt: describeName(name) });
      const button = create('button', { type: 'button' }, image);
      button.onclick = () => chooseSample(name, button);
      return button;
    }),
  );
}

const address = name => IMAGES + name.split('/').map(encodeURIComponent).join('/');

function describeName(name) {
  const [, side, view, number] = name.match(/_(left|right)_(cc|mlo)\((\d+)\)/);
  return `${side === 'left' ? 'Left' : 'Right'} breast, ${view.toUpperCase()} view, exam ${number}`;
}

async function chooseSample(name, button) {
  for (const other of find('#gallery').children) other.ariaPressed = String(other === button);
  const label = model.classes[Number(name[0]) - 1];
  await choose(
    async () => (await load(address(name))).blob(),
    `${describeName(name)}. The dataset says density ${label}.`,
    report.votes[name].split(' ').map(Number),
  );
}

async function choose(getBlob, source, votes) {
  const mine = ++choice;
  find('#error').textContent = '';
  try {
    const read = await readPatch(await getBlob());
    if (mine !== choice) return;
    const prediction = predict(model, read);
    patch = read;
    showPatch();
    showTexture();
    showAnswer(prediction);
    showVotes(votes);
    find('#source').textContent = source;
    find('#result').hidden = false;
  } catch (error) {
    if (mine !== choice) return;
    find('#result').hidden = true;
    find('#error').textContent = error.message;
  }
}

function showPatch() {
  const { levels } = model.features;
  const values = find('#reduced').checked
    ? Array.from(quantise(patch.pixels, levels), value => (value * 255) / (levels - 1))
    : patch.pixels;
  paintGrey(find('#patch'), values);
}

function showTexture() {
  const { levels } = model.features;
  const offset = pixelOffset(Number(find('#distance').value), Number(find('#angle').value));
  const quantised = quantise(patch.pixels, levels);
  const matrix = cooccurrence(quantised, patch.width, patch.height, offset, levels);
  paintMatrix(find('#matrix'), matrix);
  find('#descriptors').replaceChildren(
    ...describe(matrix, levels).flatMap((value, i) => [
      create('dt', { textContent: DESCRIPTORS[i] }),
      create('dd', { textContent: value.toFixed(3) }),
    ]),
  );
}

function showAnswer({ probabilities, outOfRange }) {
  const best = probabilities.indexOf(Math.max(...probabilities));
  find('#answer').textContent = `Density ${model.classes[best]}`;
  find('#probabilities').replaceChildren(
    ...probabilities.map((share, i) => {
      const bar = create('i');
      bar.style.width = `${share * 100}%`;
      return create(
        'div',
        { className: 'bar' },
        create('span', { textContent: model.classes[i] }),
        create('span', {}, bar),
        create('b', { textContent: `${Math.round(share * 100)}%` }),
      );
    }),
  );
  find('#warning').hidden = !outOfRange.length;
  find('#warning').textContent =
    `${outOfRange.length} of the ${model.featureNames.length} measures fall outside what the ` +
    'model was trained on, so this answer means little.';
}

/** The final model was trained with every patch, so being right on one of them proves nothing. */
function showVotes(votes) {
  find('#held-out').hidden = !votes;
  if (!votes) return;
  const total = votes.reduce((sum, count) => sum + count, 0);
  const answers = votes
    .map((count, i) => ({ count, label: model.classes[i] }))
    .filter(({ count }) => count)
    .sort((a, b) => b.count - a.count)
    .map(({ count, label }) => `${label} in ${count}`);
  find('#votes').textContent =
    `The model above was trained with this patch. Trained ${total} times without the exam, ` +
    `it answered ${answers.join(', ')}.`;
}

for (const [i, label] of model.classes.entries()) {
  const button = create('button', { type: 'button', textContent: `Class ${label}` });
  button.onclick = () => {
    density = i + 1;
    page = 0;
    showGallery();
  };
  find('#classes').append(button);
}
find('#more').onclick = () => {
  page++;
  showGallery();
};
find('#file').onchange = event => {
  const [file] = event.target.files;
  if (!file) return;
  for (const button of find('#gallery').children) button.ariaPressed = 'false';
  choose(async () => file, `${file.name}, from your device.`, null);
  // Lets the same file be chosen again.
  event.target.value = '';
};
find('#distance').append(
  ...model.features.distances.map(d => new Option(d === 1 ? '1 pixel' : `${d} pixels`, d)),
);
find('#angle').append(...ANGLES.map(angle => new Option(DIRECTIONS[angle], angle)));
find('#reduced').onchange = showPatch;
find('#distance').onchange = showTexture;
find('#angle').onchange = showTexture;

showReport(report, model.classes);
showGallery();
find('#gallery button').click();
