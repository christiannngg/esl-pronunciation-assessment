import { describe, expect, it } from "vitest";
import { meanAbsoluteError, pearson } from "./agreement";

describe("agreement", () => {
  it("computes the mean absolute error", () => {
    expect(meanAbsoluteError([1, 5, 9], [2, 5, 7])).toBeCloseTo(1);
    expect(meanAbsoluteError([], [])).toBeNull();
  });

  it("computes Pearson correlation and refuses too few points", () => {
    expect(pearson([1, 2, 3, 4], [2, 4, 6, 8])).toBeCloseTo(1);
    expect(pearson([1, 2, 3], [3, 2, 1])).toBeCloseTo(-1);
    expect(pearson([1, 2], [1, 2])).toBeNull();
    expect(pearson([1, 1, 1], [1, 2, 3])).toBeNull();
  });
});
