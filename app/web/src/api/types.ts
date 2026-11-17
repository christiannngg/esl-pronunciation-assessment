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

export interface Assessment {
  prompt_id: string;
  duration_s: number;
  sentence: SentenceScores;
  words: WordFeedback[];
  warnings: string[];
  timings: Timings;
}

export interface ApiErrorBody {
  error: string;
  message: string;
}
