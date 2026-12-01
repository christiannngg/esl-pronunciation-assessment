import type { Assessment, Comparison as BaselineResult, PhoneFeedback, WordFeedback } from "../api/types";
import { BAND_LABEL, DEFAULT_CUTS, SENTENCE_SCALE_MAX, wordBand, type BandCuts } from "../scoring/bands";
import { isFlagged } from "./WordDetail";

interface Props {
  result: Assessment;
  baseline: BaselineResult;
  cuts: BandCuts;
  /** The sensitivity chosen for the pretrained model; the baseline keeps its own 0.5 flag. */
  threshold: number;
}

const SENTENCE_ROWS = [
  ["Overall", "total"],
  ["Accuracy", "accuracy"],
  ["Fluency", "fluency"],
  ["Intonation", "prosodic"],
] as const;

function score(value: number): string {
  return `${value.toFixed(1)} / ${SENTENCE_SCALE_MAX}`;
}

function flaggedCount(words: WordFeedback[], flagged: (phone: PhoneFeedback) => boolean): number {
  return words.reduce((total, word) => total + word.phones.filter(flagged).length, 0);
}

/** The same recording scored two ways, side by side: sound statistics + random forests against the fine-tuned pretrained model. */
export function Comparison({ result, baseline, cuts, threshold }: Props) {
  return (
    <section aria-label="Comparison of two scoring methods" className="comparison">
      <h3>Two ways of scoring this recording</h3>
      <p className="hint">
        Traditional features: sound statistics (MFCC), pitch, energy and pauses with random forests. Pretrained model: a speech model fine-tuned on
        learner recordings. Both are estimates. The word labels for the traditional model use the plain 5 and 8 cut-offs; the pretrained model uses the stricter ones chosen for it.
      </p>
      <table>
        <thead>
          <tr>
            <th scope="col">&nbsp;</th>
            <th scope="col">Traditional features</th>
            <th scope="col">Pretrained model</th>
          </tr>
        </thead>
        <tbody>
          {SENTENCE_ROWS.map(([label, key]) => (
            <tr key={key}>
              <th scope="row">{label}</th>
              <td>{score(baseline.sentence[key])}</td>
              <td>{score(result.sentence[key])}</td>
            </tr>
          ))}
          {result.words.map((word, index) => {
            const other = baseline.words[index];
            return (
              <tr key={`${word.text}-${index}`}>
                <th scope="row">{word.text}</th>
                <td>{other ? `${BAND_LABEL[wordBand(other.accuracy, DEFAULT_CUTS)]} (${other.accuracy.toFixed(1)})` : "no score"}</td>
                <td>{`${BAND_LABEL[wordBand(word.accuracy, cuts)]} (${word.accuracy.toFixed(1)})`}</td>
              </tr>
            );
          })}
          <tr>
            <th scope="row">Sounds that might need practice</th>
            <td>{flaggedCount(baseline.words, (phone) => phone.flagged)}</td>
            <td>{flaggedCount(result.words, (phone) => isFlagged(phone, threshold))}</td>
          </tr>
        </tbody>
      </table>
    </section>
  );
}
