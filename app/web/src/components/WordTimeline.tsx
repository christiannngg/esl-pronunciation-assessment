import type { WordFeedback } from "../api/types";
import { BAND_LABEL, DEFAULT_CUTS, wordBand, type BandCuts } from "../scoring/bands";

interface Props {
  words: WordFeedback[];
  selectedIndex: number | null;
  onSelect: (index: number) => void;
  cuts?: BandCuts;
}

/** The sentence as a row of words, each as wide as it took to say it. */
export function WordTimeline({ words, selectedIndex, onSelect, cuts = DEFAULT_CUTS }: Props) {
  return (
    <ul className="timeline" aria-label="Words in your recording">
      {words.map((word, index) => {
        const band = wordBand(word.accuracy, cuts);
        return (
          <li key={`${word.text}-${index}`} style={{ flexGrow: Math.max(word.end - word.start, 0.15) }}>
            <button
              type="button"
              className="word"
              data-band={band}
              aria-pressed={selectedIndex === index}
              onClick={() => onSelect(index)}
            >
              <span className="word-text">{word.text}</span>{" "}
              <span className="word-band">{BAND_LABEL[band]}</span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}
