import { describe, expect, it } from "vitest";
import { wordBand } from "./bands";

const S11 = { practiceBelow: 9.6, clearFrom: 9.65 };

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

describe("wordBand with the rule the server sends", () => {
  it.each([
    [9.7, "clear"],
    [9.65, "clear"],
    [9.62, "mostly"],
    [9.6, "mostly"],
    [9.59, "practice"],
    [8, "practice"],
  ])("bands %s as %s", (accuracy, band) => {
    expect(wordBand(accuracy, S11)).toBe(band);
  });
});
