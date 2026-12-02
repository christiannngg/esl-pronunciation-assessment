import type { PhoneFeedback, WordFeedback } from "../api/types";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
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
  /** Each sound's expert score (0 to 2), in the same order, when the clip has them (demo mode). */
  expertPhones?: (number | null)[] | null;
}

export function WordDetail({ word, cuts = DEFAULT_CUTS, threshold, expertPhones }: Props) {
  return (
    <section aria-label={`Sounds in ${word.text}`} className="mt-5 border-t border-border pt-5">
      <h3 className="mb-3 flex items-center gap-3 text-2xl font-bold">
        {word.text} <Badge variant={wordBand(word.accuracy, cuts)}>{BAND_LABEL[wordBand(word.accuracy, cuts)]}</Badge>
      </h3>
      <ul className="m-0 flex list-none flex-wrap gap-2 p-0">
        {word.phones.map((phone, index) => {
          const flagged = isFlagged(phone, threshold);
          const expert = expertPhones?.[index];
          return (
            <li
              key={`${phone.phone}-${index}`}
              data-flagged={flagged}
              className={cn(
                "flex min-w-[5rem] flex-col gap-0.5 rounded-sm border px-3 py-2",
                flagged ? "border-practice/70 bg-practice/10 shadow-[0_0_14px_-4px_var(--practice)]" : "border-border bg-card",
              )}
            >
              <span className="text-lg font-bold">{phone.phone}</span>
              <span className="text-xs tabular-nums text-muted-foreground">
                {phone.score.toFixed(1)} / {PHONE_SCALE_MAX}
              </span>
              {expert != null && (
                <span className={cn("text-xs tabular-nums", expert < 1 ? "font-bold text-practice" : "text-chart-1")} data-low={expert < 1}>
                  experts {expert.toFixed(1)} / {PHONE_SCALE_MAX}
                </span>
              )}
              {flagged && <span className="text-xs font-semibold text-practice">might need practice</span>}
              {heardNote(phone) && <span className="max-w-[8rem] text-xs text-mostly">{heardNote(phone)}</span>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
