import { describe, expect, it } from "vitest";
import { wordBand } from "./bands";

describe("wordBand", () => {
  it.each([
    [10, "clear"],
    [8, "clear"],
    [7.99, "mostly"],
    [5, "mostly"],
    [4.99, "practice"],
    [0, "practice"],
  ])("bands %s as %s", (accuracy, band) => {
    expect(wordBand(accuracy)).toBe(band);
  });
});
