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
  /** US 11.7, informational only: what the phoneme recognizer made of this sound. Absent unless the server runs it. */
  heard_outcome?: "match" | "substitution" | "deletion" | null;
  /** The sound it heard instead, for a substitution (absent when it could not name one) */
  heard?: string | null;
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

/** The traditional-feature baseline's feedback for the same recording; present only when asked for with compare=baseline. */
export interface Comparison {
  label: string;
  sentence: SentenceScores;
  words: WordFeedback[];
}

export interface Assessment {
  prompt_id: string;
  duration_s: number;
  sentence: SentenceScores;
  words: WordFeedback[];
  warnings: string[];
  timings: Timings;
  decision?: Decision | null;
  baseline?: Comparison | null;
}

/** Expert scores for one word of a demo clip (src/serving/schemas.py DemoWord). */
export interface DemoWord {
  text: string;
  /** 0 to 10, null when the experts gave none */
  accuracy: number | null;
  /** each sound's expert score, 0 to 2, in the app's sound order */
  phones: (number | null)[];
}

/** A replay clip served in demo mode (ESL_DEMO=1): a held-out test recording, or the labelled failure example. */
export interface DemoClip {
  prompt_id: string;
  utt_id: string;
  kind: "held-out" | "failure example";
  split: string;
  age_group: string;
  expert: SentenceScores;
  expert_words: DemoWord[];
}

export interface ApiErrorBody {
  error: string;
  message: string;
}
