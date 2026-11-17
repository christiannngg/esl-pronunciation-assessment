export type Band = "clear" | "mostly" | "practice";

export const SENTENCE_SCALE_MAX = 10;

const CLEAR_FROM = 8;
const MOSTLY_FROM = 5;

export const BAND_LABEL: Record<Band, string> = {
  clear: "clear",
  mostly: "mostly clear",
  practice: "needs practice",
};

/** Bands a word accuracy score (0 to 10). */
export function wordBand(accuracy: number): Band {
  if (accuracy >= CLEAR_FROM) return "clear";
  if (accuracy >= MOSTLY_FROM) return "mostly";
  return "practice";
}
