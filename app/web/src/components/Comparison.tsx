import type { Assessment, Comparison as BaselineResult, PhoneFeedback, WordFeedback } from "../api/types";
import { BAND_LABEL, DEFAULT_CUTS, SENTENCE_SCALE_MAX, wordBand, type BandCuts } from "../scoring/bands";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowHead } from "@/components/ui/table";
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
    <section aria-label="Comparison of two scoring methods" className="mt-10">
      <h3 className="mb-2 text-sm font-semibold uppercase tracking-[0.2em]">Two ways of scoring this recording</h3>
      <p className="mb-4 max-w-3xl text-sm text-muted-foreground">
        Traditional features: sound statistics (MFCC), pitch, energy and pauses with random forests. Pretrained model: a speech model fine-tuned on
        learner recordings. Both are estimates. The word labels for the traditional model use the plain 5 and 8 cut-offs; the pretrained model uses the stricter ones chosen for it.
      </p>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead scope="col">&nbsp;</TableHead>
            <TableHead scope="col" className="text-chart-2">Traditional features</TableHead>
            <TableHead scope="col" className="text-chart-1">Pretrained model</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {SENTENCE_ROWS.map(([label, key]) => (
            <TableRow key={key}>
              <TableRowHead>{label}</TableRowHead>
              <TableCell>{score(baseline.sentence[key])}</TableCell>
              <TableCell>{score(result.sentence[key])}</TableCell>
            </TableRow>
          ))}
          {result.words.map((word, index) => {
            const other = baseline.words[index];
            return (
              <TableRow key={`${word.text}-${index}`}>
                <TableRowHead>{word.text}</TableRowHead>
                <TableCell>{other ? `${BAND_LABEL[wordBand(other.accuracy, DEFAULT_CUTS)]} (${other.accuracy.toFixed(1)})` : "no score"}</TableCell>
                <TableCell>{`${BAND_LABEL[wordBand(word.accuracy, cuts)]} (${word.accuracy.toFixed(1)})`}</TableCell>
              </TableRow>
            );
          })}
          <TableRow>
            <TableRowHead>Sounds that might need practice</TableRowHead>
            <TableCell>{flaggedCount(baseline.words, (phone) => phone.flagged)}</TableCell>
            <TableCell>{flaggedCount(result.words, (phone) => isFlagged(phone, threshold))}</TableCell>
          </TableRow>
        </TableBody>
      </Table>
    </section>
  );
}
