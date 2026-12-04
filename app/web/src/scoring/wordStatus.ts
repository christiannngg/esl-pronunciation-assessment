import type { WordFeedback } from "../api/types";
import { wordBand, type Band, type BandCuts } from "./bands";

/**
 * The learner view's one status per word, from both model outputs: the word score and the flagged sounds.
 * Both signals: needs practice. One of them: almost there. Neither: clear.
 */
export function wordStatus(word: WordFeedback, cuts: BandCuts): Band {
  const lowScore = wordBand(word.accuracy, cuts) === "practice";
  const flagged = word.phones.some((phone) => phone.flagged);
  if (lowScore && flagged) return "practice";
  return lowScore || flagged ? "mostly" : "clear";
}
