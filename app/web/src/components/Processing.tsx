import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";

interface Props {
  /** What is being done, in a few words. */
  label: string;
  /** Smaller line under it. */
  detail?: string;
  /** 0 to 1 when the work has known steps (the replay); omit for an indeterminate bar (one recording). */
  progress?: number;
  className?: string;
}

function clock(seconds: number): string {
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

/** A ring, a running clock and a bar: the request is in flight and the page has not frozen. */
export function Processing({ label, detail, progress, className }: Props) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 500);
    return () => clearInterval(timer);
  }, []);

  const determinate = progress !== undefined;
  return (
    <div role="status" aria-live="polite" className={cn("my-8 rounded-md border border-border bg-card px-5 py-4", className)}>
      <div className="flex items-center gap-4">
        <svg className="processing-ring size-9 shrink-0" viewBox="0 0 36 36" fill="none" aria-hidden="true">
          <circle cx="18" cy="18" r="15" stroke="rgb(255 255 255 / 0.12)" strokeWidth="3" />
          <circle className="processing-arc" cx="18" cy="18" r="15" stroke="var(--chart-1)" strokeWidth="3" strokeLinecap="round" strokeDasharray="30 70" />
        </svg>
        <div className="min-w-0 flex-1">
          <p className="m-0 text-sm font-semibold uppercase tracking-[0.18em]">{label}</p>
          {detail && <p className="m-0 mt-0.5 text-sm text-muted-foreground">{detail}</p>}
        </div>
        <span className="text-lg font-semibold tabular-nums text-chart-1" aria-hidden="true">
          {clock(elapsed)}
        </span>
      </div>
      <div
        className="processing-track mt-4 h-[3px] w-full overflow-hidden rounded-full bg-white/10"
        {...(determinate ? { role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(progress * 100), "aria-label": "Progress" } : { "aria-hidden": true })}
      >
        {determinate ? (
          <div className="h-full rounded-full bg-chart-1 shadow-[0_0_10px_var(--chart-1)] transition-[width] duration-500" style={{ width: `${Math.round(progress * 100)}%` }} />
        ) : (
          <div className="processing-sweep h-full w-1/3 rounded-full bg-chart-1 shadow-[0_0_10px_var(--chart-1)]" />
        )}
      </div>
    </div>
  );
}
