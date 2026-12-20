import { extract } from './texture.js';

const softmax = scores => {
  const highest = Math.max(...scores);
  const exponentials = scores.map(score => Math.exp(score - highest));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map(value => value / total);
};

const average = rows => rows[0].map((_, k) => rows.reduce((sum, row) => sum + row[k], 0) / rows.length);

/**
 * One answer for up to four views of an exam, as `DensityModel.predict` does.
 * `collection` is the file written by `mammodensity train`, and `model` one of its models.
 */
export function predict(collection, model, patches) {
  const { patchSize, classes, featureNames } = collection;
  for (const { width, height } of patches) {
    if (width !== patchSize || height !== patchSize) {
      throw new Error(
        `The model only knows ${patchSize}×${patchSize} patches, and this image is ` +
          `${width}×${height}. Crop it, do not resize it: texture depends on the scale.`,
      );
    }
  }
  const views = patches.map(patch => readView(collection, model, patch));
  const probabilities = average(views.map(view => view.probabilities));
  const best = probabilities.indexOf(Math.max(...probabilities));
  const threshold = model.thresholds[patches.length];
  return {
    best,
    probabilities,
    plausible: classes.filter((_, k) => k === best || probabilities[k] >= threshold),
    outOfRange: featureNames.filter((_, i) => views.some(view => isOutside(model, view.features[i], i))),
    views,
  };
}

function readView({ featureGroups }, model, patch) {
  const features = extract(patch, model.features);
  const scaled = features.map((value, i) => (value - model.mean[i]) / model.scale[i]);
  const scores = model.coefficients.map((weights, k) =>
    scaled.reduce((sum, value, i) => sum + weights[i] * value, model.intercepts[k]),
  );
  return { features, probabilities: softmax(scores), contributions: explain(featureGroups, model, scaled) };
}

/** How much each family of measures speaks for each class, against an average patch. */
function explain(groups, { coefficients }, scaled) {
  const typical = average(coefficients);
  const contributions = Object.fromEntries(groups.map(group => [group, coefficients.map(() => 0)]));
  scaled.forEach((value, i) =>
    coefficients.forEach((weights, k) => (contributions[groups[i]][k] += (weights[i] - typical[i]) * value)),
  );
  return contributions;
}

export function isOutside({ minimum, maximum }, value, i) {
  const margin = 0.05 * (maximum[i] - minimum[i]);
  return value < minimum[i] - margin || value > maximum[i] + margin;
}
