import type { PhoneFeedback, WordFeedback } from "../api/types";
import { BAND_LABEL, DEFAULT_CUTS, wordBand, type BandCuts } from "../scoring/bands";

const PHONE_SCALE_MAX = 2;

export function heardNote(phone: PhoneFeedback): string | null {
  if (phone.heard_outcome === "substitution") {
    return phone.heard ? `may have sounded like ${phone.heard}` : "may have sounded like a different sound";
  }
  if (phone.heard_outcome === "deletion") return "may have been left out";
  return null;
}

/** A sound is flagged when its probability is above the chosen sensitivity; without one, as the server decided. */
export function isFlagged(phone: PhoneFeedback, threshold?: number): boolean {
  return threshold === undefined ? phone.flagged : phone.mispronunciation_probability > threshold;
}

interface Props {
  word: WordFeedback;
  cuts?: BandCuts;
  /** When given, a sound is flagged if its probability is above this (the sensitivity slider); otherwise the server's own flag is shown. */
  threshold?: number;
}

export function WordDetail({ word, cuts = DEFAULT_CUTS, threshold }: Props) {
  return (
    <section aria-label={`Sounds in ${word.text}`} className="detail">
      <h3>
        {word.text} <span className="detail-band">{BAND_LABEL[wordBand(word.accuracy, cuts)]}</span>
      </h3>
      <ul className="phones">
        {word.phones.map((phone, index) => {
          const flagged = isFlagged(phone, threshold);
          return (
          <li key={`${phone.phone}-${index}`} data-flagged={flagged}>
            <span className="phone-symbol">{phone.phone}</span>
            <span className="phone-score">
              {phone.score.toFixed(1)} / {PHONE_SCALE_MAX}
            </span>
            {flagged && <span className="phone-flag">might need practice</span>}
            {heardNote(phone) && <span className="phone-heard">{heardNote(phone)}</span>}
          </li>
          );
        })}
      </ul>
    </section>
  );
}
