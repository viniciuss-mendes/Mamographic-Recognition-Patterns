import { create, draw, explain, percent } from './dom.js';

const TICKS = [0, 0.25, 0.5, 0.75, 1];

/**
 * One line per row, with its values as dots on a scale from 0 to 1.
 * A mark is `{ value, series, name, low, high }`; `low` and `high` draw an interval.
 */
export function dotChart(rows, { format = percent, reference } = {}) {
  const place = (element, value) => {
    element.style.left = `${value * 100}%`;
    return element;
  };
  const lines = rows.map(({ label, note, marks }) => {
    const track = create('div', { className: 'track' });
    track.append(...TICKS.map(tick => place(create('i', { className: 'tick' }), tick)));
    if (reference) track.append(place(create('i', { className: 'tick reference' }), reference));
    for (const { value, series, name, low, high } of marks) {
      const interval = low === undefined ? '' : `, from ${format(low)} to ${format(high)}`;
      if (interval) {
        const line = place(create('i', { className: `interval ${series}` }), low);
        line.style.right = `${(1 - high) * 100}%`;
        track.append(line);
      }
      const dot = place(create('i', { className: `dot ${series}`, tabIndex: 0, role: 'img' }), value);
      dot.ariaLabel = `${label}, ${name}: ${format(value)}${interval}`;
      explain(dot, dot.ariaLabel);
      track.append(dot);
    }
    const title = create('span', { className: 'label' }, label);
    if (note) title.append(create('small', {}, note));
    return create('div', { className: 'line' }, title, track, create('b', {}, format(marks[0].value)));
  });
  const axis = create('div', { className: 'track axis' });
  axis.append(...TICKS.map(tick => place(create('span', {}, format(tick)), tick)));
  const foot = create('div', { className: 'line' }, create('span'), axis, create('span'));
  return create('div', { className: 'dots' }, ...lines, foot);
}

/** Names the marks of a chart: `[[series, name], ...]`. */
export function legend(entries) {
  return create(
    'p',
    { className: 'legend' },
    ...entries.map(([series, name]) => create('span', {}, create('i', { className: `dot ${series}` }), name)),
  );
}

/** How often answers are right, for each level of confidence, against the ideal diagonal. */
export function calibrationChart(bins) {
  const [size, left, bottom, margin] = [360, 44, 44, 20];
  const [low, high] = [0.25, 1];
  const x = value => left + ((value - low) / (high - low)) * (size - left - margin);
  const y = value => size - bottom - ((value - low) / (high - low)) * (size - bottom - margin);
  const svg = draw('svg', { viewBox: `0 0 ${size} ${size}`, role: 'group' });
  svg.ariaLabel = 'Share of right answers for each level of confidence';
  for (const tick of [0.25, 0.5, 0.75, 1]) {
    svg.append(
      draw('line', { class: 'grid', x1: x(low), x2: x(high), y1: y(tick), y2: y(tick) }),
      draw('text', { x: left - 8, y: y(tick) + 4, 'text-anchor': 'end' }, percent(tick)),
      draw('text', { x: x(tick), y: size - bottom + 18, 'text-anchor': 'middle' }, percent(tick)),
    );
  }
  svg.append(
    draw('line', { class: 'ideal', x1: x(low), x2: x(high), y1: y(low), y2: y(high) }),
    draw('polyline', { points: bins.map(b => `${x(b.confidence)},${y(b.accuracy)}`).join(' ') }),
    draw('text', { x: x(low), y: 14 }, 'Right answers'),
    draw('text', { x: x(high), y: size - 6, 'text-anchor': 'end' }, 'Confidence of the answer'),
  );
  for (const { confidence, accuracy, share } of bins) {
    const dot = draw('circle', { cx: x(confidence), cy: y(accuracy), r: 5, tabindex: 0, role: 'img' });
    dot.ariaLabel =
      `${percent(confidence)} sure: right ${percent(accuracy)} of the time. ` +
      `${percent(share)} of the answers.`;
    explain(dot, dot.ariaLabel);
    svg.append(dot);
  }
  return svg;
}

/** Columns on a shared baseline: `[{ label, name, count }]`. `marked` is the one to point out. */
export function columnChart(columns, marked) {
  const highest = Math.max(...columns.map(column => column.count));
  return create(
    'div',
    { className: 'columns' },
    ...columns.map(({ label, name, count }, i) => {
      const bar = create('i');
      bar.style.height = `${(count / highest) * 100}%`;
      const column = create(
        'div',
        { tabIndex: 0, role: 'img', className: i === marked ? 'marked' : '' },
        create('span', { className: 'space' }, bar),
        create('span', {}, label),
      );
      column.ariaLabel = name;
      explain(column, name);
      return column;
    }),
  );
}
