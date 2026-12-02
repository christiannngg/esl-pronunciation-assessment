import type { SentenceScores as Scores } from "../api/types";
import { SENTENCE_SCALE_MAX, wordBand } from "../scoring/bands";
import { cn } from "@/lib/utils";

interface Row {
  label: string;
  value: number;
  large?: boolean;
}

const FILL = { clear: "bg-clear shadow-[0_0_12px_var(--clear)]", mostly: "bg-mostly shadow-[0_0_12px_var(--mostly)]", practice: "bg-practice shadow-[0_0_12px_var(--practice)]" } as const;
const TEXT = { clear: "text-clear", mostly: "text-mostly", practice: "text-practice" } as const;

function ScoreBar({ label, value, large }: Row) {
  const percent = Math.round((value / SENTENCE_SCALE_MAX) * 100);
  const band = wordBand(value);
  return (
    <div className="grid grid-cols-[6.5rem_1fr_6rem] items-center gap-4 sm:grid-cols-[8rem_1fr_7rem]">
      <span id={`score-${label}`} className={cn("text-[0.72rem] font-semibold uppercase tracking-[0.2em]", large ? "text-foreground" : "text-muted-foreground")}>
        {label}
      </span>
      <div
        className={cn("overflow-hidden rounded-full bg-white/10", large ? "h-3" : "h-1.5")}
        role="meter"
        aria-labelledby={`score-${label}`}
        aria-valuemin={0}
        aria-valuemax={SENTENCE_SCALE_MAX}
        aria-valuenow={Number(value.toFixed(1))}
      >
        <div className={cn("h-full rounded-full", FILL[band])} style={{ width: `${percent}%` }} />
      </div>
      <span className="text-right tabular-nums">
        <span className={cn("font-bold", TEXT[band], large ? "text-3xl" : "text-lg")}>{value.toFixed(1)}</span>{" "}
        <span className="text-xs text-muted-foreground">/ {SENTENCE_SCALE_MAX}</span>
      </span>
    </div>
  );
}

export function SentenceScores({ scores }: { scores: Scores }) {
  return (
    <div className="grid gap-5">
      <ScoreBar label="Overall" value={scores.total} large />
      <ScoreBar label="Accuracy" value={scores.accuracy} />
      <ScoreBar label="Fluency" value={scores.fluency} />
      <ScoreBar label="Intonation" value={scores.prosodic} />
    </div>
  );
}
