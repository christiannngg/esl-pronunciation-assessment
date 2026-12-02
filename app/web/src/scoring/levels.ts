import type { Band } from "./bands";

/** What the learner view calls each band. One colour system for scores and words: green, amber, red. */
export const LEARNER_BAND_LABEL: Record<Band, string> = {
  clear: "Clear",
  mostly: "Almost there",
  practice: "Needs practice",
};

export interface ScoreLevel {
  band: Band;
  label: string;
  /** The whole-number scores this level covers, for the legend */
  range: string;
  /** What it means for the speaker, in one short sentence */
  meaning: string;
}

export const SCORE_LEVELS: readonly ScoreLevel[] = [
  { band: "clear", label: LEARNER_BAND_LABEL.clear, range: "8 to 10", meaning: "Easy to understand. Great job." },
  { band: "mostly", label: LEARNER_BAND_LABEL.mostly, range: "5 to 7", meaning: "People can understand you, with some sounds to work on." },
  { band: "practice", label: LEARNER_BAND_LABEL.practice, range: "0 to 4", meaning: "Hard to understand in places. Practice the words marked below." },
];

/** The learner sees whole numbers; the level is decided from the number they see, so the two never disagree. */
export function displayScore(value: number): number {
  return Math.max(0, Math.min(10, Math.round(value)));
}

export function scoreLevel(value: number): ScoreLevel {
  const shown = displayScore(value);
  return shown >= 8 ? SCORE_LEVELS[0] : shown >= 5 ? SCORE_LEVELS[1] : SCORE_LEVELS[2];
}

/** The four scores the server returns, in plain words. */
export const SKILLS = [
  { key: "accuracy", label: "Sounds", question: "Are the individual sounds correct?" },
  { key: "fluency", label: "Smoothness", question: "Do you speak without long stops?" },
  { key: "prosodic", label: "Melody", question: "Does your voice rise and fall naturally?" },
] as const;
