import type { SentenceScores as Scores } from "../api/types";
import { SENTENCE_SCALE_MAX } from "../scoring/bands";

interface Row {
  label: string;
  value: number;
}

function ScoreBar({ label, value }: Row) {
  const percent = Math.round((value / SENTENCE_SCALE_MAX) * 100);
  return (
    <div className="score-row">
      <span id={`score-${label}`}>{label}</span>
      <div
        className="bar"
        role="meter"
        aria-labelledby={`score-${label}`}
        aria-valuemin={0}
        aria-valuemax={SENTENCE_SCALE_MAX}
        aria-valuenow={Number(value.toFixed(1))}
      >
        <div className="bar-fill" style={{ width: `${percent}%` }} />
      </div>
      <span className="score-value">
        {value.toFixed(1)} <span className="scale">/ {SENTENCE_SCALE_MAX}</span>
      </span>
    </div>
  );
}

export function SentenceScores({ scores }: { scores: Scores }) {
  return (
    <div className="scores">
      <ScoreBar label="Overall" value={scores.total} />
      <ScoreBar label="Accuracy" value={scores.accuracy} />
      <ScoreBar label="Fluency" value={scores.fluency} />
      <ScoreBar label="Intonation" value={scores.prosodic} />
    </div>
  );
}
