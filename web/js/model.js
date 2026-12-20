import { extract } from './texture.js';

/** Classifies a patch with the model exported by `mammodensity train`. */
export function predict(model, patch) {
  const { patchSize } = model;
  if (patch.width !== patchSize || patch.height !== patchSize) {
    throw new Error(
      `The model only knows ${patchSize}×${patchSize} patches, and this image is ` +
        `${patch.width}×${patch.height}. Crop it, do not resize it: texture depends on the scale.`,
    );
  }
  const features = extract(patch, model.features);
  const scores = model.coefficients.map((weights, k) =>
    features.reduce(
      (sum, value, i) => sum + (weights[i] * (value - model.mean[i])) / model.scale[i],
      model.intercepts[k],
    ),
  );
  const highest = Math.max(...scores);
  const exponentials = scores.map(score => Math.exp(score - highest));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return {
    features,
    probabilities: exponentials.map(value => value / total),
    outOfRange: model.featureNames.filter((_, i) => {
      const margin = 0.05 * (model.maximum[i] - model.minimum[i]);
      return features[i] < model.minimum[i] - margin || features[i] > model.maximum[i] + margin;
    }),
  };
}
