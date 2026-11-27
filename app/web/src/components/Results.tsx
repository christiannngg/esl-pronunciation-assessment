import { useState } from "react";
import type { Assessment } from "../api/types";
import { WARNING_COPY } from "../copy/errors";
import { SentenceScores } from "./SentenceScores";
import { WordDetail } from "./WordDetail";
import { WordTimeline } from "./WordTimeline";

export function Results({ result }: { result: Assessment }) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const selectedWord = selectedIndex === null ? null : result.words[selectedIndex];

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
      <WordTimeline words={result.words} selectedIndex={selectedIndex} onSelect={setSelectedIndex} />
      {selectedWord && <WordDetail word={selectedWord} />}

      <p className="disclaimer">
        These scores are estimates to help you practise, not a grade. Word and sound feedback is less reliable than the
        overall scores, so use it as a guide.
      </p>
    </section>
  );
}
