import type { DemoWord, WordFeedback } from "../api/types";
import { BAND_LABEL, DEFAULT_CUTS, wordBand, type Band, type BandCuts } from "../scoring/bands";

interface Props {
  words: WordFeedback[];
  selectedIndex: number | null;
  /** Overrides the score-only band, for a view that also counts flagged sounds. */
  bandOf?: (word: WordFeedback) => Band;
  onSelect: (index: number) => void;
  cuts?: BandCuts;
  /** Expert word scores (demo mode), shown under each word's band. */
  expertWords?: DemoWord[] | null;
  /** Wording for the three bands; the learner view uses plainer words. */
  labels?: Record<Band, string>;
  /** Show the model's number under each word. The learner view shows only the colour and its name. */
  showScores?: boolean;
}

/** The sentence as a row of words, each as wide as it took to say it. */
export function WordTimeline({ words, selectedIndex, onSelect, cuts = DEFAULT_CUTS, expertWords, labels = BAND_LABEL, showScores = true, bandOf }: Props) {
  return (
    <ul className="mt-3 flex list-none flex-wrap gap-1 p-0 sm:flex-nowrap" aria-label="Words in your recording">
      {words.map((word, index) => {
        const band = bandOf ? bandOf(word) : wordBand(word.accuracy, cuts);
        const expert = expertWords?.[index]?.accuracy;
        return (
          <li key={`${word.text}-${index}`} className="min-w-[5.5rem] basis-0" style={{ flexGrow: Math.max(word.end - word.start, 0.15) }}>
            <button type="button" className="word" data-band={band} aria-pressed={selectedIndex === index} onClick={() => onSelect(index)}>
              <span className="word-text">{word.text}</span> <span className="word-band">{labels[band]}</span>{" "}
              {showScores && (
                <span className="word-score">
                  model {word.accuracy.toFixed(1)}
                  {expert != null && <> · experts {expert.toFixed(0)}</>}
                </span>
              )}
            </button>
          </li>
        );
      })}
    </ul>
  );
}
