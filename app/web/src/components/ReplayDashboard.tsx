import { useRef, useState } from "react";
import { ApiError, assess, fetchClipAudio } from "../api/client";
import type { Assessment, DemoClip } from "../api/types";
import { meanAbsoluteError, pearson } from "../scoring/agreement";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowHead } from "@/components/ui/table";
import { cn } from "@/lib/utils";
import { ErrorNotice } from "./ErrorNotice";
import { clipLabel } from "./ExpertComparison";
import { Processing } from "./Processing";
import { ReplayScatter, type ScatterPoint } from "./ReplayScatter";
import { Results } from "./Results";

type Run = { status: "running" } | { status: "done"; result: Assessment; audio: Blob } | { status: "failed"; error: ApiError };

interface Props {
  clips: DemoClip[];
  sensitivity?: number | null;
  onSensitivityChange?: (value: number) => void;
}

async function scoreClip(clip: DemoClip): Promise<{ result: Assessment; audio: Blob }> {
  const audio = await fetchClipAudio(clip.prompt_id);
  try {
    return { result: await assess(audio, clip.prompt_id, { compare: "baseline" }), audio };
  } catch (error) {
    // Without the baseline bundle the replay still works; the scatter then shows the model only.
    if (error instanceof ApiError && error.code === "compare_unavailable") return { result: await assess(audio, clip.prompt_id), audio };
    throw error;
  }
}

function format(value: number | null, digits = 2): string {
  return value === null ? "—" : value.toFixed(digits);
}

/** Replays the held-out clips through the live backend and plots each prediction against the experts as it arrives. */
export function ReplayDashboard({ clips, sensitivity, onSensitivityChange }: Props) {
  const heldOut = clips.filter((clip) => clip.kind === "held-out");
  const failure = clips.find((clip) => clip.kind === "failure example") ?? null;
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const [order, setOrder] = useState<string[]>([]);
  const [runningId, setRunningId] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const generation = useRef(0);

  const runClip = async (clip: DemoClip, gen: number) => {
    setRunningId(clip.prompt_id);
    setRuns((current) => ({ ...current, [clip.prompt_id]: { status: "running" } }));
    try {
      const { result, audio } = await scoreClip(clip);
      if (gen !== generation.current) return;
      setRuns((current) => ({ ...current, [clip.prompt_id]: { status: "done", result, audio } }));
      setOrder((current) => [...current.filter((id) => id !== clip.prompt_id), clip.prompt_id]);
    } catch (error) {
      if (gen !== generation.current) return;
      const apiError = error instanceof ApiError ? error : new ApiError("unexpected_error", "Something went wrong.");
      setRuns((current) => ({ ...current, [clip.prompt_id]: { status: "failed", error: apiError } }));
    }
  };

  const runAll = async () => {
    const gen = ++generation.current;
    setRuns({});
    setOrder([]);
    setSelectedId(null);
    for (const clip of heldOut) {
      if (gen !== generation.current) return;
      await runClip(clip, gen);
    }
    if (gen === generation.current) setRunningId(null);
  };

  const runOne = async (clip: DemoClip) => {
    const gen = generation.current;
    await runClip(clip, gen);
    if (gen === generation.current) {
      setRunningId(null);
      setSelectedId(clip.prompt_id);
    }
  };

  const reset = () => {
    generation.current += 1;
    setRuns({});
    setOrder([]);
    setRunningId(null);
    setSelectedId(null);
  };

  const byId = new Map(clips.map((clip) => [clip.prompt_id, clip]));
  const points: ScatterPoint[] = order
    .map((id) => {
      const run = runs[id];
      const clip = byId.get(id);
      if (!clip || clip.kind !== "held-out" || run?.status !== "done") return null;
      return { id, expert: clip.expert.total, model: run.result.sentence.total, baseline: run.result.baseline?.sentence.total ?? null };
    })
    .filter((point): point is ScatterPoint => point !== null);

  const truth = points.map((p) => p.expert);
  const model = points.map((p) => p.model);
  const withBaseline = points.filter((p) => p.baseline !== null);
  const baseline = withBaseline.map((p) => p.baseline as number);
  const closer = withBaseline.filter((p) => Math.abs(p.model - p.expert) < Math.abs((p.baseline as number) - p.expert)).length;
  const busy = runningId !== null;

  const selectedClip = selectedId ? (byId.get(selectedId) ?? null) : null;
  const selectedRun = selectedId ? runs[selectedId] : undefined;

  const modelClip = (clip: DemoClip) => {
    const run = runs[clip.prompt_id];
    return run?.status === "done" ? run.result.sentence.total : null;
  };
  const gapClass = (clip: DemoClip) => {
    const value = modelClip(clip);
    if (value === null) return "";
    const gap = Math.abs(value - clip.expert.total);
    return gap < 1 ? "text-clear" : gap < 2 ? "text-mostly" : "text-practice";
  };

  return (
    <section aria-labelledby="replay-heading" className="replay">
      <h2 id="replay-heading" className="mb-3 text-3xl font-extrabold uppercase tracking-[0.08em]">
        Held-out replay
      </h2>
      <p className="mb-8 max-w-3xl text-base text-muted-foreground">
        {heldOut.length} recordings from test speakers the model never saw in training, chosen by a fixed rule before the model was run. Each one goes
        through the same scoring path as a live recording, and is plotted against the scores human experts gave it.
      </p>

      <div className="flex flex-wrap gap-3">
        <Button type="button" size="lg" disabled={busy} onClick={() => void runAll()}>
          {order.length > 0 ? "Run all again" : `Run all ${heldOut.length}`}
        </Button>
        {failure && (
          <Button type="button" size="lg" variant="outline" disabled={busy} onClick={() => void runOne(failure)}>
            Failure example ({failure.prompt_id})
          </Button>
        )}
        <Button type="button" size="lg" variant="ghost" disabled={!busy && Object.keys(runs).length === 0} onClick={reset}>
          Reset
        </Button>
      </div>
      {busy && (
        <Processing
          label={`Scoring ${runningId}…`}
          detail={`${points.length} of ${heldOut.length} done`}
          progress={runningId === failure?.prompt_id ? undefined : points.length / Math.max(heldOut.length, 1)}
        />
      )}

      <div className="mt-8 grid items-start gap-8 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <ReplayScatter points={points} selectedId={selectedId} runningId={runningId} onSelect={setSelectedId} />
        <div aria-live="polite">
          <p className="mb-6 flex flex-wrap items-center gap-2 text-sm">
            <span className="legend-model" aria-hidden="true" /> <span className="text-chart-1">Pretrained model</span>
            <span className="legend-baseline ml-4" aria-hidden="true" /> <span className="text-chart-2">Traditional features</span>
          </p>
          <dl className="grid gap-6">
            <div>
              <dt className="text-[0.7rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Clips scored</dt>
              <dd className="text-4xl font-bold tabular-nums" data-testid="replay-count">
                {points.length} of {heldOut.length}
              </dd>
            </div>
            <div>
              <dt className="text-[0.7rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Average distance from the experts</dt>
              <dd className="text-lg tabular-nums">
                model <strong className="text-4xl text-chart-1" data-testid="replay-model-mae">{format(meanAbsoluteError(model, truth))}</strong>
                {withBaseline.length > 0 && (
                  <>
                    {" "}
                    · baseline{" "}
                    <strong className="text-4xl text-chart-2" data-testid="replay-baseline-mae">
                      {format(
                        meanAbsoluteError(
                          baseline,
                          withBaseline.map((p) => p.expert),
                        ),
                      )}
                    </strong>
                  </>
                )}
              </dd>
            </div>
            <div>
              <dt className="text-[0.7rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Correlation with the experts</dt>
              <dd className="text-lg tabular-nums">
                model <strong className="text-4xl text-chart-1">{format(pearson(model, truth))}</strong>
                {withBaseline.length > 0 && (
                  <>
                    {" "}
                    · baseline{" "}
                    <strong className="text-4xl text-chart-2">
                      {format(
                        pearson(
                          baseline,
                          withBaseline.map((p) => p.expert),
                        ),
                      )}
                    </strong>
                  </>
                )}
              </dd>
            </div>
            {withBaseline.length > 0 && (
              <div>
                <dt className="text-[0.7rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Model closer to the experts</dt>
                <dd className="text-4xl font-bold tabular-nums text-clear" data-testid="replay-closer">
                  {closer} of {withBaseline.length} clips
                </dd>
              </div>
            )}
          </dl>
          <p className="mt-6 text-sm text-muted-foreground">Twelve clips show the pattern; they are not a test set. The test-set numbers come from 125 speakers.</p>
        </div>
      </div>

      <Table className="mt-10">
        <TableHeader>
          <TableRow>
            <TableHead scope="col">Clip</TableHead>
            <TableHead scope="col">Speaker</TableHead>
            <TableHead scope="col">Experts</TableHead>
            <TableHead scope="col" className="text-chart-1">Model</TableHead>
            <TableHead scope="col" className="text-chart-2">Baseline</TableHead>
            <TableHead scope="col">&nbsp;</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {[...heldOut, ...(failure ? [failure] : [])].map((clip) => {
            const run = runs[clip.prompt_id];
            return (
              <TableRow key={clip.prompt_id} data-selected={selectedId === clip.prompt_id} data-kind={clip.kind}>
                <TableRowHead className={clip.kind === "failure example" ? "text-practice" : undefined}>{clip.prompt_id}</TableRowHead>
                <TableCell>{clip.kind === "held-out" ? clip.age_group : "training split"}</TableCell>
                <TableCell>{clip.expert.total.toFixed(0)}</TableCell>
                <TableCell className={cn("font-semibold", gapClass(clip))}>{run?.status === "done" ? run.result.sentence.total.toFixed(1) : run?.status === "running" ? "…" : ""}</TableCell>
                <TableCell className="text-chart-2">{run?.status === "done" && run.result.baseline ? run.result.baseline.sentence.total.toFixed(1) : ""}</TableCell>
                <TableCell className="text-right">
                  {run?.status === "done" && (
                    <Button type="button" variant="outline" size="sm" onClick={() => setSelectedId(clip.prompt_id)}>
                      Open
                    </Button>
                  )}
                  {run?.status === "failed" && <span className="text-xs font-semibold text-practice">{run.error.code}</span>}
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>

      {selectedClip && selectedRun?.status === "failed" && <ErrorNotice error={selectedRun.error} />}
      {selectedClip && selectedRun?.status === "done" && (
        <div className="mt-12">
          <p className="mb-0 text-sm text-muted-foreground">
            <strong className="text-foreground">{selectedClip.prompt_id}</strong> · {clipLabel(selectedClip)}
          </p>
          <Results
            key={selectedClip.prompt_id}
            result={selectedRun.result}
            audio={selectedRun.audio}
            expert={selectedClip}
            sensitivity={sensitivity}
            onSensitivityChange={onSensitivityChange}
          />
        </div>
      )}
    </section>
  );
}
