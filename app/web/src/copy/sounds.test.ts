import { describe, expect, it } from "vitest";
import { describeSound } from "./sounds";

describe("describeSound", () => {
  it("gives a plain-language name with an example word", () => {
    expect(describeSound("W").text).toMatch(/as in/);
  });
  it("copes with stress digits", () => {
    expect(describeSound("IY1").spell).toBe(describeSound("IY").spell);
  });
});
