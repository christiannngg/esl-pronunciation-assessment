import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowHead } from "@/components/ui/table";
import type { Assessment, DemoClip } from "../api/types";

const ROWS = [
  ["Overall", "total"],
  ["Accuracy", "accuracy"],
  ["Fluency", "fluency"],
  ["Intonation", "prosodic"],
] as const;

export function clipLabel(clip: DemoClip): string {
  return clip.kind === "held-out"
    ? `Held-out test speaker (${clip.age_group}), never seen in training`
    : "Training-split clip, shown only as a failure example";
}

/** The model's sentence scores next to the human experts' for a replayed clip (and the baseline's, when it was asked for). */
export function ExpertComparison({ result, clip }: { result: Assessment; clip: DemoClip }) {
  const baseline = result.baseline;
  return (
    <section aria-label="Model and expert scores" className="mt-10">
      <h3 className="mb-4 flex flex-wrap items-center gap-3 text-sm font-semibold uppercase tracking-[0.2em]">
        Model vs human experts{" "}
        <Badge variant={clip.kind === "held-out" ? "clear" : "practice"} data-kind={clip.kind}>
          {clipLabel(clip)}
        </Badge>
      </h3>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead scope="col">&nbsp;</TableHead>
            <TableHead scope="col" className="text-foreground">Experts</TableHead>
            <TableHead scope="col" className="text-chart-1">Pretrained model</TableHead>
            {baseline && (
              <TableHead scope="col" className="text-chart-2">
                Traditional features
              </TableHead>
            )}
          </TableRow>
        </TableHeader>
        <TableBody>
          {ROWS.map(([label, key]) => {
            const truth = clip.expert[key];
            const model = result.sentence[key];
            return (
              <TableRow key={key}>
                <TableRowHead>{label}</TableRowHead>
                <TableCell className="font-bold">{truth.toFixed(0)}</TableCell>
                <TableCell>
                  {model.toFixed(1)} <span className={deltaClass(model - truth)}>({signed(model - truth)})</span>
                </TableCell>
                {baseline && (
                  <TableCell>
                    {baseline.sentence[key].toFixed(1)} <span className={deltaClass(baseline.sentence[key] - truth)}>({signed(baseline.sentence[key] - truth)})</span>
                  </TableCell>
                )}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      <p className="mt-3 text-sm text-muted-foreground">Scores out of 10. In brackets: difference from the experts.</p>
    </section>
  );
}

function signed(value: number): string {
  return `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(1)}`;
}

/** Close to the experts is green, a long way off is red: the colour reads the same way the numbers do. */
function deltaClass(value: number): string {
  const size = Math.abs(value);
  return size < 0.75 ? "text-clear" : size < 1.5 ? "text-mostly" : "text-practice";
}
