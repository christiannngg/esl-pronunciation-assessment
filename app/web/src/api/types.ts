// Mirrors src/serving/schemas.py. Keep both files in step.

export interface Prompt {
  id: string;
  text: string;
}

export interface PhoneFeedback {
  phone: string;
  start: number;
  end: number;
  /** 0 to 2 */
  score: number;
  mispronunciation_probability: number;
  flagged: boolean;
}

export interface WordFeedback {
  text: string;
  start: number;
  end: number;
  /** 0 to 10 */
  accuracy: number;
  phones: PhoneFeedback[];
}

export interface SentenceScores {
  /** All four are 0 to 10 */
  accuracy: number;
  fluency: number;
  prosodic: number;
  total: number;
}

export interface Timings {
  decode_s: number;
  align_s: number;
  score_s: number;
}

/** The rule the feedback was produced with (src/serving/decision.py). Absent on older servers: the client then uses the Sprint 9 rule. */
export interface Decision {
  rule: string;
  /** A sound is flagged when its mispronunciation probability is above this */
  phone_threshold: number;
  /** A word is "needs practice" below this accuracy */
  practice_below: number;
  /** A word is "clear" from this accuracy */
  clear_from: number;
}

export interface Assessment {
  prompt_id: string;
  duration_s: number;
  sentence: SentenceScores;
  words: WordFeedback[];
  warnings: string[];
  timings: Timings;
  decision?: Decision | null;
}

export interface ApiErrorBody {
  error: string;
  message: string;
}
