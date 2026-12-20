import { calibrationChart, columnChart, dotChart, legend } from './charts.js';
import { create, explain, fillTable, find, load, percent } from './dom.js';

const exact = value => `${(value * 100).toFixed(1)}%`;
const points = value => (value * 100).toFixed(1);
const GUESSING = 0.25;

/** Agreement between radiologists on the four classes, as published. The Method page has the sources. */
const RADIOLOGISTS = [
  { label: '12 radiologists', note: 'Ciatto, 2005', value: 0.54, low: 0.02, high: 0.77 },
  { label: '19 radiologists', note: 'Gard, 2015', value: 0.46, low: 0.02, high: 0.72 },
];

const [report, { classes }] = await Promise.all(
  ['data/evaluation.json', 'data/models.json'].map(async path =>
    (await load(path, 'The report could not be loaded. Reload the page.')).json(),
  ),
).catch(error => {
  find('#error').textContent = error.message;
  throw error;
});

function showAccuracy({ dataset, protocol, current, legacy, gain }) {
  const exams = current.perExam;
  find('#protocol').textContent =
    `${dataset.patches} patches from ${dataset.exams} exams. Every exam stays whole, so the model is ` +
    `always tested on exams it never saw. Averages of ${protocol.repeats} rounds of ` +
    `${protocol.folds}-fold cross-validation.`;
  find('#accuracy-text').textContent =
    'With the four views of an exam together, the model names the right class in ' +
    `${percent(exams.accuracy)} of the exams. One patch alone gets ${percent(current.accuracy)}, ` +
    `${points(gain.mean)} points more than the original classifier of 2022 ` +
    `(95% interval of the gain: ${gain.interval.map(points).join(' to ')}).`;
  const row = (label, note, series, { accuracy, accuracyInterval: [low, high] }) => ({
    label,
    note,
    marks: [{ value: accuracy, low, high, series, name: 'right answers' }],
  });
  find('#accuracy-chart').replaceChildren(
    dotChart(
      [
        row('Exam', 'four views', 'main', exams),
        row('Patch', 'one view', 'main', current),
        row('Original', 'one view', 'other', legacy),
      ],
      { reference: GUESSING },
    ),
  );
  fillTable(
    find('#accuracy-table'),
    ['', 'Exam', 'Patch', 'Original'],
    [
      ['Right class', 'accuracy'],
      ['Right or one class away', 'withinOneClass'],
      ['Dense or not', 'denseVsNonDense'],
    ].map(([name, key]) => [name, ...[exams, current, legacy].map(result => percent(result[key]))]),
  );
}

function showAgreement({ current }) {
  const ours = (note, value) => ({
    label: 'This model',
    note,
    marks: [{ value, series: 'main', name: 'kappa' }],
  });
  const theirs = RADIOLOGISTS.map(({ label, note, ...mark }) => ({
    label,
    note,
    marks: [{ ...mark, series: 'other', name: 'mean kappa between pairs' }],
  }));
  find('#agreement-chart').replaceChildren(
    dotChart([ours('exams', current.perExam.kappa), ours('patches', current.kappa), ...theirs], {
      format: value => value.toFixed(2),
    }),
  );
}

function showConfusion({ current }) {
  const { confusion } = find('#unit').value === 'exams' ? current.perExam : current;
  const shares = confusion.map(counts => {
    const total = counts.reduce((sum, count) => sum + count, 0);
    return counts.map(count => count / total);
  });
  const table = fillTable(
    find('#confusion'),
    ['', ...classes.map(name => `Said ${name}`)],
    shares.map((row, truth) => [`Is ${classes[truth]}`, ...row.map(share => Math.round(share * 100))]),
  );
  [...table.tBodies[0].rows].forEach((row, truth) =>
    [...row.cells].slice(1).forEach((cell, answer) => {
      cell.style.setProperty('--share', `${shares[truth][answer] * 50}%`);
      cell.classList.toggle('right', truth === answer);
      explain(cell, `Density ${classes[truth]} answered as ${classes[answer]}: ${exact(shares[truth][answer])}`);
    }),
  );
  const worst = shares
    .flatMap((row, truth) => row.map((share, answer) => ({ share, truth, answer })))
    .filter(({ truth, answer }) => truth !== answer)
    .reduce((a, b) => (b.share > a.share ? b : a));
  find('#confusion-text').textContent =
    `The most common mistake is to say ${classes[worst.answer]} when it is ${classes[worst.truth]}: ` +
    `${percent(worst.share)} of that class.`;
}

function showConfidence({ calibration, conformal }) {
  find('#calibration-text').textContent =
    'On the dashed line, answers given with 70% are right 70% of the time. ' +
    `The model is ${points(calibration.expectedError)} points away from it on average.`;
  find('#calibration-chart').replaceChildren(calibrationChart(calibration.bins));
  fillTable(
    find('#calibration-table'),
    ['Confidence', 'Right', 'Share of answers'],
    calibration.bins.map(bin => [bin.confidence, bin.accuracy, bin.share].map(exact)),
  );

  const [patch, exam] = conformal.reports;
  find('#sets-text').textContent =
    'Instead of one class, the model can list every class that is still plausible. The list is built to ' +
    `hold the right one ${percent(conformal.confidence)} of the time. With four views it comes down to ` +
    `one class in ${percent(exam.sizes[0])} of the exams; with a single view, in ${percent(patch.sizes[0])}.`;
  fillTable(
    find('#sets-table'),
    ['The list', 'Exam', 'Patch'],
    [
      ['Holds the right class', ({ coverage }) => coverage],
      ['Has one class', ({ sizes }) => sizes[0]],
      ['Has two classes', ({ sizes }) => sizes[1]],
      ['Has three or four', ({ sizes }) => sizes[2] + sizes[3]],
      ['Is right when it has one', ({ singleAccuracy }) => singleAccuracy],
    ].map(([name, read]) => [name, percent(read(exam)), percent(read(patch))]),
  );
}

function showRobustness({ robustness }) {
  const worst = robustness.reduce((a, b) => (b.patches < a.patches ? b : a));
  const noise = robustness.find(({ change }) => change === 'Noise');
  const [untouched] = robustness;
  find('#robustness-text').textContent =
    'The test patches were changed in ways that do not change the breast. The model also learns from noisy ' +
    `and blurred copies, which took the result under noise from ${percent(noise.withoutCopies.patches)} to ` +
    `${percent(noise.patches)}. The price is ${points(untouched.withoutCopies.patches - untouched.patches)} ` +
    `points on untouched patches. Its weakest point is ${worst.change.toLowerCase()}, with ${percent(worst.patches)}.`;
  find('#robustness-chart').replaceChildren(
    legend([
      ['main', 'Trained with copies'],
      ['other hollow', 'Without them'],
    ]),
    dotChart(
      robustness.map(({ change, trained, patches, withoutCopies }) => ({
        label: change,
        note: trained ? 'seen in training' : '',
        marks: [
          { value: patches, series: 'main', name: 'trained with copies' },
          { value: withoutCopies.patches, series: 'other hollow', name: 'without copies' },
        ],
      })),
      { reference: GUESSING },
    ),
  );
  fillTable(
    find('#robustness-table'),
    ['', 'Patches', 'Exams', 'Patches, no copies', 'Exams, no copies'],
    robustness.map(({ change, patches, exams, withoutCopies }) => [
      change,
      ...[patches, exams, withoutCopies.patches, withoutCopies.exams].map(exact),
    ]),
  );
}

function nameMeasures(groups) {
  const parts = [
    ['Fine texture', 'Haralick texture'],
    ['Local patterns', 'Local patterns'],
    ['Brightness', 'Brightness'],
  ]
    .filter(([group]) => groups.includes(group))
    .map(([, name]) => name);
  return parts.length === 3 ? 'All three' : parts.join(' and ').replace(/ and ./, text => text.toLowerCase());
}

function showCandidates({ candidates }) {
  const rows = candidates.map(({ groups, patches, exams }) => ({ name: nameMeasures(groups), patches, exams }));
  const best = key => rows.reduce((a, b) => (b[key] > a[key] ? b : a));
  const used = rows.at(-1);
  find('#candidates-text').textContent =
    `The model uses all three families: ${exact(used.patches)} of the patches and ${exact(used.exams)} of the ` +
    `exams. The highest figures were ${exact(best('patches').patches)} for patches ` +
    `(${best('patches').name.toLowerCase()}) and ${exact(best('exams').exams)} for exams ` +
    `(${best('exams').name.toLowerCase()}). With 100 exams, gaps this small do not tell them apart.`;
  find('#candidates-chart').replaceChildren(
    legend([
      ['main', 'Exams'],
      ['main hollow', 'Patches'],
    ]),
    dotChart(
      rows.map(({ name, patches, exams }) => ({
        label: name,
        marks: [
          { value: exams, series: 'main', name: 'exams' },
          { value: patches, series: 'main hollow', name: 'patches' },
        ],
      })),
      { reference: GUESSING },
    ),
  );
  fillTable(
    find('#candidates-table'),
    ['', 'Exams', 'Patches'],
    rows.map(({ name, exams, patches }) => [name, exact(exams), exact(patches)]),
  );
}

function showSeeds({ original: { seed, originalAccuracy, splits, randomSplits } }) {
  find('#seeds-text').textContent =
    `The original study split the patches once, with random seed ${seed}, and got ` +
    `${percent(originalAccuracy)} right. Over ${splits.toLocaleString('en')} seeds, the same classifier ` +
    `goes from ${percent(randomSplits.min)} to ${percent(randomSplits.max)}. That is why the numbers ` +
    'above are averages of many splits.';
  const { edges, counts } = randomSplits.histogram;
  const first = counts.findIndex(Boolean);
  const bins = counts.slice(first, counts.findLastIndex(Boolean) + 1).map((count, i) => {
    const from = Math.ceil(edges[first + i] * 100);
    return { count, label: from, range: `${from}% or ${from + 1}%` };
  });
  const own = bins.findLastIndex(({ label }) => label <= Math.round(originalAccuracy * 100));
  find('#seeds-chart').replaceChildren(
    columnChart(
      bins.map(bin => ({ ...bin, name: `${bin.range} right: ${bin.count} seeds` })),
      own,
    ),
    create('p', { className: 'small' }, 'Accuracy in %. The coloured column holds the original split.'),
  );
  fillTable(
    find('#seeds-table'),
    ['Accuracy', 'Seeds'],
    bins.map(({ count, range }) => [range, count]),
  );
}

find('#unit').onchange = () => showConfusion(report);
for (const show of [
  showAccuracy,
  showAgreement,
  showConfusion,
  showConfidence,
  showRobustness,
  showCandidates,
  showSeeds,
]) {
  show(report);
}
