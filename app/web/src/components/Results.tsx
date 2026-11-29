import { useState } from "react";
import type { Assessment } from "../api/types";
import { WARNING_COPY } from "../copy/errors";
import { DEFAULT_CUTS, DEFAULT_PHONE_THRESHOLD, type BandCuts } from "../scoring/bands";
import { SentenceScores } from "./SentenceScores";
import { WordDetail } from "./WordDetail";
import { WordTimeline } from "./WordTimeline";

export function Results({ result }: { result: Assessment }) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const selectedWord = selectedIndex === null ? null : result.words[selectedIndex];

  const decision = result.decision;
  const cuts: BandCuts = decision
    ? { practiceBelow: decision.practice_below, clearFrom: decision.clear_from }
    : DEFAULT_CUTS;
  const defaultThreshold = decision ? decision.phone_threshold : DEFAULT_PHONE_THRESHOLD;
  // The chosen sensitivity belongs to one result: a new assessment starts from the server's setting again.
  const [chosen, setChosen] = useState<{ result: Assessment; value: number } | null>(null);
  const threshold = chosen && chosen.result === result ? chosen.value : defaultThreshold;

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

      <div className="sensitivity">
        <label htmlFor="sound-sensitivity">Sound sensitivity</label>
        <input
          id="sound-sensitivity"
          type="range"
          min={0.01}
          max={0.5}
          step={0.005}
          value={threshold}
          onChange={(event) => setChosen({ result, value: Number(event.target.value) })}
          aria-valuetext={`flag a sound when its mispronunciation probability is above ${threshold.toFixed(3)}`}
        />
        <span className="hint">
          Further left flags more sounds, including some that are fine. Further right flags fewer and misses more.
        </span>
      </div>

      <p className="disclaimer">
        These scores are estimates to help you practise, not a grade. Word and sound feedback is less reliable than the
        overall scores, so use it as a guide.
      </p>
    </section>
  );
}
