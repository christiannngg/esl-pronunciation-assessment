import type { WordFeedback } from "../api/types";
import { BAND_LABEL, wordBand } from "../scoring/bands";

const PHONE_SCALE_MAX = 2;

export function WordDetail({ word }: { word: WordFeedback }) {
  return (
    <section aria-label={`Sounds in ${word.text}`} className="detail">
      <h3>
        {word.text} <span className="detail-band">{BAND_LABEL[wordBand(word.accuracy)]}</span>
      </h3>
      <ul className="phones">
        {word.phones.map((phone, index) => (
          <li key={`${phone.phone}-${index}`} data-flagged={phone.flagged}>
            <span className="phone-symbol">{phone.phone}</span>
            <span className="phone-score">
              {phone.score.toFixed(1)} / {PHONE_SCALE_MAX}
            </span>
            {phone.flagged && <span className="phone-flag">might need practice</span>}
          </li>
        ))}
      </ul>
    </section>
  );
}
