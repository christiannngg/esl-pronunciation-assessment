import { describe, expect, it } from "vitest";
import { displayScore, scoreLevel } from "./levels";

describe("scoreLevel", () => {
  it("decides the level from the rounded number the learner sees", () => {
    expect(displayScore(7.6)).toBe(8);
    expect(scoreLevel(7.6).band).toBe("clear");
    expect(scoreLevel(7.4).band).toBe("mostly");
    expect(scoreLevel(4.6).band).toBe("mostly");
    expect(scoreLevel(4.4).band).toBe("practice");
  });
});
