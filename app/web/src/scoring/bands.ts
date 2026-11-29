export type Band = "clear" | "mostly" | "practice";

export const SENTENCE_SCALE_MAX = 10;

const CLEAR_FROM = 8;
const MOSTLY_FROM = 5;

export interface BandCuts {
  /** below this a word is "needs practice" */
  practiceBelow: number;
  /** from this a word is "clear" */
  clearFrom: number;
}

/** The Sprint 9 cut-offs, used when the server does not send its rule. */
export const DEFAULT_CUTS: BandCuts = { practiceBelow: MOSTLY_FROM, clearFrom: CLEAR_FROM };
export const DEFAULT_PHONE_THRESHOLD = 0.5;

export const BAND_LABEL: Record<Band, string> = {
  clear: "clear",
  mostly: "mostly clear",
  practice: "needs practice",
};

/** Bands a word accuracy score (0 to 10). */
export function wordBand(accuracy: number, cuts: BandCuts = DEFAULT_CUTS): Band {
  if (accuracy >= cuts.clearFrom) return "clear";
  if (accuracy >= cuts.practiceBelow) return "mostly";
  return "practice";
}
