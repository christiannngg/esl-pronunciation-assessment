import { useState } from "react";
import type { Assessment } from "../api/types";
import { WARNING_COPY } from "../copy/errors";
import { DEFAULT_CUTS, DEFAULT_PHONE_THRESHOLD, type BandCuts } from "../scoring/bands";
import { Comparison } from "./Comparison";
import { SentenceScores } from "./SentenceScores";
import { WordDetail, isFlagged } from "./WordDetail";
import { WordTimeline } from "./WordTimeline";

interface Props {
  result: Assessment;
  /** The learner's chosen sensitivity, kept by the parent so it survives a new recording. Without it the slider starts from the server's setting for every result. */
  sensitivity?: number | null;
  onSensitivityChange?: (value: number) => void;
}

export function Results({ result, sensitivity, onSensitivityChange }: Props) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const selectedWord = selectedIndex === null ? null : result.words[selectedIndex];

  const decision = result.decision;
  const cuts: BandCuts = decision
    ? { practiceBelow: decision.practice_below, clearFrom: decision.clear_from }
    : DEFAULT_CUTS;
  const defaultThreshold = decision ? decision.phone_threshold : DEFAULT_PHONE_THRESHOLD;
  // The chosen sensitivity belongs to one result: a new assessment starts from the server's setting again.
  const [chosen, setChosen] = useState<{ result: Assessment; value: number } | null>(null);
  const threshold = sensitivity != null ? sensitivity : chosen && chosen.result === result ? chosen.value : defaultThreshold;
  const highest = Math.max(0, ...result.words.flatMap((word) => word.phones.map((phone) => phone.mispronunciation_probability)));
  const flagged = result.words.reduce((total, word) => total + word.phones.filter((phone) => isFlagged(phone, threshold)).length, 0);
  const change = (value: number) => {
    setChosen({ result, value });
    onSensitivityChange?.(value);
  };

  return (
    <section aria-labelledby="results-heading" className="results">
      <h2 id="results-heading">Your feedback</h2>

      {result.warnings.map((code) => (
        <p key={code} role="status" className="notice">
          {WARNING_COPY[code] ?? code}
        </p>
      ))}

      <SentenceScores scores={result.sentence} />

      <h3>Word by word</h3>
      <p className="hint">Select a word to see its sounds. The label under each word is its rating (clear, mostly clear or needs practice), not a button.</p>
      <WordTimeline words={result.words} selectedIndex={selectedIndex} onSelect={setSelectedIndex} cuts={cuts} />
      {selectedWord && <WordDetail word={selectedWord} cuts={cuts} threshold={threshold} />}

      {result.baseline && <Comparison result={result} baseline={result.baseline} cuts={cuts} threshold={threshold} />}

      <div className="sensitivity">
        <label htmlFor="sound-sensitivity">Sound sensitivity</label>
        <input
          id="sound-sensitivity"
          type="range"
          min={0.001}
          max={0.5}
          step={0.001}
          value={threshold}
          onChange={(event) => change(Number(event.target.value))}
          aria-valuetext={`flag a sound when its mispronunciation probability is above ${threshold.toFixed(3)}`}
        />
        <span className="hint">
          Further left flags more sounds, including some that are fine. Further right flags fewer and misses more.
        </span>
        <span className="hint" data-testid="sensitivity-readout">
          Flagging sounds above {threshold.toFixed(3)}: {flagged} flagged. The highest value in this recording is {highest.toFixed(3)}.
        </span>
      </div>

      <p className="disclaimer">
        These scores are estimates to help you practise, not a grade. Word and sound feedback is less reliable than the
        overall scores, so use it as a guide.
      </p>
    </section>
  );
}
