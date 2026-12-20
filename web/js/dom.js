export const find = selector => document.querySelector(selector);

export const percent = value => `${Math.round(value * 100)}%`;

export function create(tag, properties = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
}

export function draw(tag, attributes = {}, ...children) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

/** Fills a table. The first cell of each row is its heading. */
export function fillTable(table, columns, rows) {
  const heading = (text, scope) => create('th', { scope }, text);
  table.replaceChildren(
    create('thead', {}, create('tr', {}, ...columns.map(column => heading(column, 'col')))),
    create(
      'tbody',
      {},
      ...rows.map(([first, ...cells]) =>
        create('tr', {}, heading(first, 'row'), ...cells.map(cell => create('td', {}, cell))),
      ),
    ),
  );
  return table;
}

/** Fetches a file, or fails with a message that can be shown. */
export async function load(path, problem) {
  const response = await fetch(path).catch(() => null);
  if (!response?.ok) throw new Error(problem);
  return response;
}

const tooltip = create('div', { id: 'tooltip', role: 'tooltip', hidden: true });

/** Shows a text next to an element, on hover and on focus. */
export function explain(element, text) {
  const show = () => {
    document.body.append(tooltip);
    tooltip.textContent = text;
    tooltip.hidden = false;
    const box = element.getBoundingClientRect();
    const { width, height } = tooltip.getBoundingClientRect();
    const left = box.left + (box.width - width) / 2;
    tooltip.style.left = `${Math.max(4, Math.min(innerWidth - width - 4, left))}px`;
    tooltip.style.top = `${Math.max(4, box.top - height - 6)}px`;
  };
  const hide = () => (tooltip.hidden = true);
  element.addEventListener('pointerenter', show);
  element.addEventListener('focus', show);
  element.addEventListener('pointerleave', hide);
  element.addEventListener('blur', hide);
}
