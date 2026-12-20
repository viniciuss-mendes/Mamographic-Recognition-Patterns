import { create, draw, explain, find } from './dom.js';

const percent = value => `${Math.round(value * 100)}%`;
const range = ([low, high]) => `${percent(low)} to ${percent(high)}`;

/** Shows the numbers written by `mammodensity evaluate`. None of them is typed by hand. */
export function showReport({ dataset, protocol, current, legacy, gain, original }, classes) {
  find('#protocol').textContent =
    `${dataset.patches} patches from ${dataset.exams} exams, ${dataset.viewsPerExam} views each. ` +
    'Exams were kept whole: the model never answers about an exam it has seen a part of. ' +
    `Averages of ${protocol.repeats} rounds of ${protocol.folds}-fold cross-validation.`;

  showTiles([
    [current.accuracy, 'of patches right', `95% interval ${range(current.accuracyInterval)}. Guessing gives 25%.`],
    [current.perExam.accuracy, 'of exams right', `When the four views answer together. 95% interval ${range(current.perExam.accuracyInterval)}.`],
    [current.withinOneClass, 'at most one class away', 'Right, or mistaken for a neighbouring class.'],
    [current.denseVsNonDense, 'right on dense or not', 'Classes I and II against III and IV.'],
  ]);
  showConfusion(current.confusion, classes);
  showIntervals([
    { name: 'New', ...current },
    { name: 'Original', ...legacy },
  ]);
  const points = value => (value * 100).toFixed(1);
  find('#gain').textContent =
    `The new one gets ${points(gain.mean)} points more. ` +
    `The 95% interval of that gain goes from ${gain.interval.map(points).join(' to ')}.`;
  showSeeds(original);
}

function showTiles(tiles) {
  find('#tiles').replaceChildren(
    ...tiles.map(([value, name, note]) =>
      create(
        'div',
        { className: 'panel' },
        create('strong', { textContent: percent(value) }),
        create('p', { textContent: name }),
        create('p', { className: 'hint', textContent: note }),
      ),
    ),
  );
}

// More is darker on the light theme and lighter on the dark one. Each with its text colour.
const STEPS = [
  { fill: ['#e6f1fe', '#17263a'], text: ['#191919', '#ffffff'] },
  { fill: ['#b6d5f8', '#0e3d7e'], text: ['#191919', '#ffffff'] },
  { fill: ['#84b9f3', '#1757ac'], text: ['#191919', '#ffffff'] },
  { fill: ['#2370cd', '#2370cd'], text: ['#ffffff', '#ffffff'] },
  { fill: ['#0f4a96', '#84b9f3'], text: ['#ffffff', '#191919'] },
];

function showConfusion(confusion, classes) {
  const heading = (text, scope) => Object.assign(create('th', { textContent: text }), { scope });
  const rows = confusion.map((counts, truth) => {
    const total = counts.reduce((sum, count) => sum + count, 0);
    const cells = counts.map((count, answer) => {
      const share = count / total;
      const { fill, text } = STEPS[Math.min(STEPS.length - 1, Math.floor(share * 6))];
      const cell = create('td', { textContent: Math.round(share * 100) });
      cell.style.background = `light-dark(${fill})`;
      cell.style.color = `light-dark(${text})`;
      cell.classList.toggle('right', truth === answer);
      explain(
        cell,
        `Density ${classes[truth]} answered as ${classes[answer]}: ${(share * 100).toFixed(1)}%`,
      );
      return cell;
    });
    return create('tr', {}, heading(`Is ${classes[truth]}`, 'row'), ...cells);
  });
  const head = create('tr', {}, create('td'), ...classes.map(c => heading(`Said ${c}`, 'col')));
  find('#confusion').replaceChildren(create('thead', {}, head), create('tbody', {}, ...rows));

  const worst = confusion
    .flatMap((counts, truth) => counts.map((count, answer) => ({ count, truth, answer })))
    .filter(({ truth, answer }) => truth !== answer)
    .reduce((a, b) => (b.count > a.count ? b : a));
  find('#confusion-note').textContent =
    `The most common mistake is to say ${classes[worst.answer]} when it is ${classes[worst.truth]}.`;
}

function showIntervals(rows) {
  const [width, left, right, rowHeight] = [480, 70, 20, 60];
  const bottom = 22 + rows.length * rowHeight;
  const x = value => left + value * (width - left - right);
  const svg = draw('svg', { viewBox: `0 0 ${width} ${bottom + 24}`, role: 'img' });
  svg.ariaLabel = rows
    .map(r => `${r.name}: ${percent(r.accuracy)}, interval ${range(r.accuracyInterval)}`)
    .join('. ');
  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
    const chance = tick === 0.25;
    svg.append(
      draw('line', { class: chance ? 'reference' : 'grid', x1: x(tick), x2: x(tick), y1: 18, y2: bottom }),
      draw('text', { x: x(tick), y: bottom + 18, 'text-anchor': 'middle' }, percent(tick)),
    );
    if (chance) svg.append(draw('text', { x: x(tick), y: 11, 'text-anchor': 'middle' }, 'Guessing 25%'));
  }
  rows.forEach(({ name, accuracy, accuracyInterval: [low, high] }, i) => {
    const y = 22 + (i + 0.5) * rowHeight;
    const colour = i ? 'var(--other)' : 'var(--series)';
    const hit = draw('rect', { class: 'hit', x: x(low) - 8, y: y - 18, width: x(high) - x(low) + 16, height: 36 });
    explain(hit, `${name}: ${(accuracy * 100).toFixed(1)}%, 95% interval ${range([low, high])}`);
    svg.append(
      draw('text', { class: 'strong', x: 0, y: y + 4 }, name),
      draw('line', { x1: x(low), x2: x(high), y1: y, y2: y, style: `stroke: ${colour}`, 'stroke-width': 2, 'stroke-linecap': 'round' }),
      draw('circle', { cx: x(accuracy), cy: y, r: 6, style: `fill: ${colour}; stroke: var(--surface)`, 'stroke-width': 2 }),
      draw('text', { class: 'strong', x: x(high) + 10, y: y + 4 }, percent(accuracy)),
      hit,
    );
  });
  find('#intervals').replaceChildren(svg);
}

function showSeeds({ seed, originalAccuracy, splits, randomSplits }) {
  find('#seeds-text').textContent =
    `The original study split the patches once, with random seed ${seed}, and got ` +
    `${percent(originalAccuracy)} right. Over ${splits.toLocaleString('en')} seeds, the same ` +
    `classifier goes from ${percent(randomSplits.min)} to ${percent(randomSplits.max)}.`;

  const { edges, counts } = randomSplits.histogram;
  const first = counts.findIndex(count => count);
  const last = counts.findLastIndex(count => count);
  const bins = counts.slice(first, last + 1).map((count, i) => {
    const from = Math.ceil(edges[first + i] * 100);
    return { count, from, label: `${from}% or ${from + 1}%` };
  });
  const [width, height, left, top, bottom] = [900, 260, 44, 28, 44];
  const slot = (width - left) / bins.length;
  const highest = Math.ceil(Math.max(...counts) / 50) * 50;
  const y = count => top + (1 - count / highest) * (height - top - bottom);
  const svg = draw('svg', { viewBox: `0 0 ${width} ${height}`, role: 'group' });
  svg.ariaLabel = 'How many seeds gave each accuracy';
  for (let tick = 0; tick <= highest; tick += 50) {
    svg.append(
      draw('line', { class: 'grid', x1: left, x2: width, y1: y(tick), y2: y(tick) }),
      draw('text', { x: left - 8, y: y(tick) + 4, 'text-anchor': 'end' }, tick),
    );
  }
  bins.forEach(({ count, from, label }, i) => {
    const thickness = Math.min(24, slot - 2);
    const x = left + i * slot + (slot - thickness) / 2;
    const tall = y(0) - y(count);
    const r = Math.min(4, tall);
    const hit = draw('rect', { class: 'hit', x: left + i * slot, y: top, width: slot, height: y(0) - top, tabindex: 0, role: 'img' });
    hit.ariaLabel = `${count} seeds gave ${label}`;
    explain(hit, hit.ariaLabel);
    svg.append(
      hit,
      draw('path', {
        class: 'column',
        d: `M${x} ${y(0)}v${r - tall}q0 ${-r} ${r} ${-r}h${thickness - 2 * r}q${r} 0 ${r} ${r}v${tall - r}z`,
      }),
      draw('text', { x: x + thickness / 2, y: height - 26, 'text-anchor': 'middle' }, `${from}%`),
    );
  });
  // A bin holds two percentages, so each of them is half a slot wide.
  const place = left + ((originalAccuracy * 100 - bins[0].from + 0.5) / 2) * slot;
  svg.append(
    draw('line', { class: 'reference', x1: place, x2: place, y1: 8, y2: y(0) }),
    draw('text', { class: 'strong', x: place + 8, y: 16 }, `Original split, ${percent(originalAccuracy)}`),
    draw('text', { x: (left + width) / 2, y: height - 4, 'text-anchor': 'middle' }, 'Patches answered correctly'),
  );
  find('#seeds').replaceChildren(svg);

  const line = (tag, ...texts) => create('tr', {}, ...texts.map(text => create(tag, { textContent: text })));
  find('#seeds-table').replaceChildren(
    create('thead', {}, line('th', 'Accuracy', 'Seeds')),
    create('tbody', {}, ...bins.map(({ label, count }) => line('td', label, count))),
  );
}
