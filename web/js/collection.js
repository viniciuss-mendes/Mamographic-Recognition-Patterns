import { load } from './dom.js';

// The patches are read from the repository, so that the site does not publish another copy.
const IMAGES = ['localhost', '127.0.0.1'].includes(location.hostname)
  ? '../data/images/'
  : 'https://raw.githubusercontent.com/viniciuss-mendes/Mamographic-Recognition-Patterns/main/data/images/';
const LETTERS = { 1: 'd', 2: 'e', 3: 'f', 4: 'g' };

/** In the order radiologists hang them: the right breast on the left, CC above MLO. */
const VIEWS = [
  { file: 'right_cc', short: 'R CC', name: 'right breast, CC' },
  { file: 'left_cc', short: 'L CC', name: 'left breast, CC' },
  { file: 'right_mlo', short: 'R MLO', name: 'right breast, MLO' },
  { file: 'left_mlo', short: 'L MLO', name: 'left breast, MLO' },
];

/** An exam is written as its class and its number, as in `3-120`. */
export function parseExam(id) {
  const [density, number] = id.split('-').map(Number);
  return { density, number };
}

/** The four views of an exam, each with its image file. */
export function fetchExam(id) {
  const { density, number } = parseExam(id);
  return Promise.all(
    VIEWS.map(async ({ file, short, name }) => {
      const path = `${density}/p_${LETTERS[density]}_${file}(${number}).png`;
      const address = IMAGES + path.split('/').map(encodeURIComponent).join('/');
      const response = await load(address, 'The images of this exam could not be loaded. Try again.');
      return { short, name, file: path, blob: await response.blob() };
    }),
  );
}
