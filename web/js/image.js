/** Reads an image as 8-bit grey, the way the Python package does. */
export async function readPatch(blob) {
  const start = new Uint8Array(await blob.slice(0, 25).arrayBuffer());
  const isPng = start[0] === 0x89 && start[1] === 0x50;
  // A browser would cut these down to 8 bits without saying so.
  if (isPng && start[24] === 16) throw new Error('Only 8-bit images are supported.');
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' });
  } catch {
    throw new Error('This file could not be read as an image.');
  }
  const { width, height } = bitmap;
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const context = canvas.getContext('2d');
  context.drawImage(bitmap, 0, 0);
  const { data } = context.getImageData(0, 0, width, height);
  const pixels = new Uint8Array(width * height);
  for (let i = 0; i < pixels.length; i++) {
    const [r, g, b] = data.subarray(i * 4, i * 4 + 3);
    pixels[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
  }
  return { pixels, width, height };
}

/** Paints grey values from 0 to 255 on a canvas. */
export function paintGrey(canvas, values) {
  paint(canvas, values, value => [value, value, value]);
}

// One hue from dark to light, over the near-black of the empty cells.
const RAMP = ['#10151c', '#0e3d7e', '#1b64be', '#338ced', '#84b9f3', '#e6f1fe'].map(hex =>
  [1, 3, 5].map(at => parseInt(hex.slice(at, at + 2), 16)),
);

/** Paints a matrix of probabilities. The square root keeps rare pairs visible. */
export function paintMatrix(canvas, matrix) {
  const highest = Math.max(...matrix);
  paint(canvas, matrix, value => {
    const place = Math.sqrt(value / highest) * (RAMP.length - 1);
    const below = Math.min(Math.floor(place), RAMP.length - 2);
    return RAMP[below].map((from, i) => from + (place - below) * (RAMP[below + 1][i] - from));
  });
}

function paint(canvas, values, colour) {
  const context = canvas.getContext('2d');
  const image = context.createImageData(canvas.width, canvas.height);
  values.forEach((value, i) => image.data.set([...colour(value), 255], i * 4));
  context.putImageData(image, 0, 0);
}
