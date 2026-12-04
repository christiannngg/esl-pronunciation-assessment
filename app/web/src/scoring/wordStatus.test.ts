import { describe, expect, it } from "vitest";
import type { WordFeedback } from "../api/types";
import { wordStatus } from "./wordStatus";

const CUTS = { practiceBelow: 9.6, clearFrom: 9.65 };

function word(accuracy: number, flagged: boolean): WordFeedback {
  return { text: "game", accuracy, phones: [{ phone: "EY", flagged }] } as WordFeedback;
}

describe("wordStatus", () => {
  it.each([
    [9.9, false, "clear"],
    [9.62, false, "clear"],
    [9.0, false, "mostly"],
    [9.9, true, "mostly"],
    [9.0, true, "practice"],
  ] as const)("score %s, flagged sound %s: %s", (accuracy, flagged, expected) => {
    expect(wordStatus(word(accuracy, flagged), CUTS)).toBe(expected);
  });
});
