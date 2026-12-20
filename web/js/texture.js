// The same arithmetic as src/mammodensity/glcm.py, lbp.py and features.py.
// tests/test_site.py runs both on the same patches and fails if they drift apart.

export const ANGLES = [0, 45, 90, 135];
export const DESCRIPTORS = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'entropy', 'correlation'];
const PERCENTILES = [5, 25, 50, 75, 95];

/** @typedef {{ pixels: Uint8Array, width: number, height: number }} Patch */

/** Maps 8-bit grey values to equal bins. */
export function quantise(pixels, levels) {
  return Uint8Array.from(pixels, value => Math.floor((value * levels) / 256));
}

/** Displacement in pixels, down and to the right. */
export function pixelOffset(distance, degrees) {
  const angle = (degrees * Math.PI) / 180;
  return { dy: Math.round(Math.sin(angle) * distance), dx: Math.round(Math.cos(angle) * distance) };
}

/** Symmetric co-occurrence matrix as probabilities, row by row. */
export function cooccurrence(quantised, width, height, { dy, dx }, levels) {
  const matrix = new Float64Array(levels * levels);
  const [left, right] = [Math.max(0, -dx), width - Math.max(0, dx)];
  for (let y = 0; y < height - dy; y++) {
    for (let x = left; x < right; x++) {
      const first = quantised[y * width + x];
      const second = quantised[(y + dy) * width + x + dx];
      matrix[first * levels + second]++;
      matrix[second * levels + first]++;
    }
  }
  const total = 2 * (height - dy) * (right - left);
  return matrix.map(count => count / total);
}

/** The descriptors of one matrix, in the order of DESCRIPTORS. */
export function describe(matrix, levels) {
  let [contrast, dissimilarity, homogeneity, squares, entropy, mean] = [0, 0, 0, 0, 0, 0];
  matrix.forEach((p, k) => {
    if (p === 0) return;
    const i = Math.floor(k / levels);
    const difference = Math.abs(i - (k % levels));
    contrast += difference ** 2 * p;
    dissimilarity += difference * p;
    homogeneity += p / (1 + difference ** 2);
    squares += p * p;
    entropy -= p * Math.log2(p);
    mean += i * p;
  });
  let [variance, covariance] = [0, 0];
  matrix.forEach((p, k) => {
    const i = Math.floor(k / levels) - mean;
    variance += i * i * p;
    covariance += i * ((k % levels) - mean) * p;
  });
  // A flat patch has no variance. By convention it is perfectly correlated.
  const correlation = variance > 1e-15 ? covariance / variance : 1;
  return [contrast, dissimilarity, homogeneity, Math.sqrt(squares), entropy, correlation];
}

function textureFeatures({ pixels, width, height }, { levels, distances }) {
  const quantised = quantise(pixels, levels);
  return distances.flatMap(distance => {
    const sums = DESCRIPTORS.map(() => 0);
    for (const angle of ANGLES) {
      const matrix = cooccurrence(quantised, width, height, pixelOffset(distance, angle), levels);
      describe(matrix, levels).forEach((value, i) => (sums[i] += value));
    }
    return sums.map(sum => sum / ANGLES.length);
  });
}

const NEIGHBOURS = 8;
const UNIT = 256;

/** A position between two pixels, as the first one and the weight of the second. */
function split(offset) {
  const whole = Math.floor(offset + 1e-9);
  return [whole, Math.round((offset - whole) * UNIT)];
}

/** Share of the inner pixels with each uniform local binary pattern. */
export function patternHistogram({ pixels, width, height }, radius) {
  const circle = Array.from({ length: NEIGHBOURS }, (_, k) => {
    const angle = (2 * Math.PI * k) / NEIGHBOURS;
    const [top, down] = split(-radius * Math.sin(angle));
    const [left, right] = split(radius * Math.cos(angle));
    const corners = [
      [0, 0, (UNIT - down) * (UNIT - right)],
      [0, 1, (UNIT - down) * right],
      [1, 0, down * (UNIT - right)],
      [1, 1, down * right],
    ];
    return corners
      .filter(([, , weight]) => weight)
      .map(([dy, dx, weight]) => ({ step: (top + dy) * width + left + dx, weight }));
  });
  const counts = new Array(NEIGHBOURS + 2).fill(0);
  for (let y = radius; y < height - radius; y++) {
    for (let x = radius; x < width - radius; x++) {
      const at = y * width + x;
      const centre = pixels[at] * UNIT ** 2;
      const lighter = circle.map(
        corners => corners.reduce((sum, { step, weight }) => sum + weight * pixels[at + step], 0) >= centre,
      );
      const changes = lighter.filter((value, k) => value !== lighter.at(k - 1)).length;
      counts[changes <= 2 ? lighter.filter(Boolean).length : NEIGHBOURS + 1]++;
    }
  }
  const total = (width - 2 * radius) * (height - 2 * radius);
  return counts.map(count => count / total);
}

function intensityFeatures({ pixels }) {
  const average = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  const values = Array.from(pixels);
  const mean = average(values);
  const std = Math.sqrt(average(values.map(value => (value - mean) ** 2)));
  const skewness = std > 0 ? average(values.map(value => (value - mean) ** 3)) / std ** 3 : 0;
  const sorted = values.sort((a, b) => a - b);
  const percentiles = PERCENTILES.map(percentile => {
    const position = (percentile / 100) * (sorted.length - 1);
    const below = Math.floor(position);
    const above = Math.min(below + 1, sorted.length - 1);
    return sorted[below] + (position - below) * (sorted[above] - sorted[below]);
  });
  return [mean, std, skewness, ...percentiles];
}

/** Feature vector of one patch, in the order of the feature names of the model. */
export function extract(patch, config) {
  return [
    ...textureFeatures(patch, config),
    ...config.radii.flatMap(radius => patternHistogram(patch, radius)),
    ...(config.intensity ? intensityFeatures(patch) : []),
  ];
}
