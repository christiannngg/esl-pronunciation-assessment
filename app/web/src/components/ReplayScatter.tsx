import { SENTENCE_SCALE_MAX } from "../scoring/bands";

export interface ScatterPoint {
  id: string;
  expert: number;
  model: number;
  baseline: number | null;
}

interface Props {
  points: ScatterPoint[];
  selectedId: string | null;
  runningId: string | null;
  onSelect: (id: string) => void;
}

const SIZE = 420;
const PAD = 48;
const PLOT = SIZE - PAD - 16;
const sx = (v: number) => PAD + (v / SENTENCE_SCALE_MAX) * PLOT;
const sy = (v: number) => 16 + PLOT - (v / SENTENCE_SCALE_MAX) * PLOT;
const TICKS = [0, 2, 4, 6, 8, 10];

/** Expert overall score against predicted overall score, one column per clip: the pretrained model (filled) and the baseline (open). */
export function ReplayScatter({ points, selectedId, runningId, onSelect }: Props) {
  // Expert totals are whole numbers, so clips with the same score are spread a little sideways to stay visible.
  const seen = new Map<number, number>();
  const placed = points.map((point) => {
    const k = seen.get(point.expert) ?? 0;
    seen.set(point.expert, k + 1);
    const offset = k === 0 ? 0 : (k % 2 === 1 ? 1 : -1) * Math.ceil(k / 2) * 0.2;
    return { ...point, x: point.expert + offset };
  });

  return (
    <svg
      className="scatter"
      viewBox={`0 0 ${SIZE} ${SIZE}`}
      role="img"
      aria-label={`Expert against predicted overall score for ${points.length} clips`}
    >
      {TICKS.map((t) => (
        <g key={t}>
          <line className="scatter-grid" x1={sx(0)} x2={sx(10)} y1={sy(t)} y2={sy(t)} />
          <line className="scatter-grid" x1={sx(t)} x2={sx(t)} y1={sy(0)} y2={sy(10)} />
          <text className="scatter-tick" x={sx(t)} y={sy(0) + 16} textAnchor="middle">
            {t}
          </text>
          <text className="scatter-tick" x={sx(0) - 8} y={sy(t) + 4} textAnchor="end">
            {t}
          </text>
        </g>
      ))}
      <line className="scatter-identity" x1={sx(0)} y1={sy(0)} x2={sx(10)} y2={sy(10)} />
      <text className="scatter-identity-label" x={sx(9.6)} y={sy(9.9)} textAnchor="end">
        perfect agreement
      </text>
      <text className="scatter-axis" x={sx(5)} y={SIZE - 6} textAnchor="middle">
        Experts' overall score
      </text>
      <text className="scatter-axis" transform={`translate(14 ${sy(5)}) rotate(-90)`} textAnchor="middle">
        Predicted overall score
      </text>
      {placed.map((p) => (
        <g
          key={p.id}
          className="scatter-clip"
          data-selected={selectedId === p.id}
          data-latest={runningId === null && placed[placed.length - 1]?.id === p.id}
          onClick={() => onSelect(p.id)}
          role="button"
          tabIndex={0}
          aria-label={`${p.id}: experts ${p.expert}, model ${p.model.toFixed(1)}${p.baseline != null ? `, baseline ${p.baseline.toFixed(1)}` : ""}`}
          onKeyDown={(event) => (event.key === "Enter" || event.key === " ") && onSelect(p.id)}
        >
          {p.baseline != null && (
            <>
              <line className="scatter-link" x1={sx(p.x)} x2={sx(p.x)} y1={sy(p.baseline)} y2={sy(p.model)} />
              <rect
                className="scatter-baseline"
                x={sx(p.x) - 5}
                y={sy(p.baseline) - 5}
                width={10}
                height={10}
                transform={`rotate(45 ${sx(p.x)} ${sy(p.baseline)})`}
              />
            </>
          )}
          <circle className="scatter-model" cx={sx(p.x)} cy={sy(p.model)} r={7} />
          {(selectedId === p.id || placed[placed.length - 1]?.id === p.id || Math.abs(p.model - p.expert) >= 1.5) && (
            <text className="scatter-id" x={sx(p.x) + 10} y={sy(p.model) + 4}>
              {p.id}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}
