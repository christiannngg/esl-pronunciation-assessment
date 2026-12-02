/** Agreement between predicted and expert scores, for the replay dashboard. Descriptive only: 12 clips is not a test set. */

export function meanAbsoluteError(predicted: number[], truth: number[]): number | null {
  if (predicted.length === 0 || predicted.length !== truth.length) return null;
  return predicted.reduce((total, value, i) => total + Math.abs(value - truth[i]), 0) / predicted.length;
}

/** Pearson correlation; null with fewer than 3 pairs or no spread. */
export function pearson(a: number[], b: number[]): number | null {
  if (a.length < 3 || a.length !== b.length) return null;
  const mean = (xs: number[]) => xs.reduce((t, v) => t + v, 0) / xs.length;
  const ma = mean(a);
  const mb = mean(b);
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < a.length; i += 1) {
    num += (a[i] - ma) * (b[i] - mb);
    da += (a[i] - ma) ** 2;
    db += (b[i] - mb) ** 2;
  }
  return da > 0 && db > 0 ? num / Math.sqrt(da * db) : null;
}
