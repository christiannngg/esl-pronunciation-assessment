import { useState } from "react";
import type { Assessment, DemoClip } from "../api/types";
import { WARNING_COPY } from "../copy/errors";
import { DEFAULT_CUTS, DEFAULT_PHONE_THRESHOLD, wordBand, type BandCuts } from "../scoring/bands";
import { Alert } from "@/components/ui/alert";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Comparison } from "./Comparison";
import { ExpertComparison } from "./ExpertComparison";
import { SentenceScores } from "./SentenceScores";
import { Waveform } from "./Waveform";
import { WordDetail, isFlagged } from "./WordDetail";
import { WordTimeline } from "./WordTimeline";

/** "server" = the rule the server sent (the Sprint 11 operating points by default); "v1" = the Sprint 9 defaults (flag above 0.5, bands at 5 and 8). */
export type FeedbackRule = "server" | "v1";

interface Props {
  result: Assessment;
  /** The learner's chosen sensitivity, kept by the parent so it survives a new recording. Without it the slider starts from the server's setting for every result. */
  sensitivity?: number | null;
  onSensitivityChange?: (value: number) => void;
  /** The recording that was scored; when given, a waveform lets the viewer hear each word. */
  audio?: Blob | null;
  /** Expert scores for this recording (demo mode, held-out clips). */
  expert?: DemoClip | null;
}

export function Results({ result, sensitivity, onSensitivityChange, audio, expert }: Props) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [rule, setRule] = useState<FeedbackRule>("server");
  const selectedWord = selectedIndex === null ? null : result.words[selectedIndex];

  const decision = result.decision;
  const canSwitchRule = Boolean(decision && decision.rule !== "v1");
  const useV1 = rule === "v1" || !decision;
  const cuts: BandCuts = useV1 || !decision ? DEFAULT_CUTS : { practiceBelow: decision.practice_below, clearFrom: decision.clear_from };
  const defaultThreshold = useV1 || !decision ? DEFAULT_PHONE_THRESHOLD : decision.phone_threshold;
  // The chosen sensitivity belongs to one result: a new assessment starts from the server's setting again.
  const [chosen, setChosen] = useState<{ result: Assessment; value: number } | null>(null);
  const threshold = sensitivity != null ? sensitivity : chosen && chosen.result === result ? chosen.value : defaultThreshold;
  const highest = Math.max(0, ...result.words.flatMap((word) => word.phones.map((phone) => phone.mispronunciation_probability)));
  const flagged = result.words.reduce((total, word) => total + word.phones.filter((phone) => isFlagged(phone, threshold)).length, 0);
  const practiceWords = result.words.filter((word) => wordBand(word.accuracy, cuts) === "practice").length;
  const change = (value: number) => {
    setChosen({ result, value });
    onSensitivityChange?.(value);
  };
  const switchRule = (next: FeedbackRule) => {
    setRule(next);
    change(next === "v1" || !decision ? DEFAULT_PHONE_THRESHOLD : decision.phone_threshold);
  };
  const expertLow = expert ? expert.expert_words.filter((word) => word.accuracy != null && word.accuracy < 7).length : null;

  return (
    <section aria-labelledby="results-heading" className="mt-14 border-t border-foreground pt-10">
      <h2 id="results-heading" className="mb-8 text-3xl font-extrabold uppercase tracking-[0.08em]">
        Your feedback
      </h2>

      {result.warnings.map((code) => (
        <Alert key={code} role="status" variant="warning" className="mb-6">
          {WARNING_COPY[code] ?? code}
        </Alert>
      ))}

      <SentenceScores scores={result.sentence} />
      {expert && <ExpertComparison result={result} clip={expert} />}

      {canSwitchRule && (
        <fieldset className="mt-10 rounded-md border border-border px-5 pb-4 pt-2">
          <legend className="px-2 text-[0.72rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Feedback rule</legend>
          <RadioGroup value={rule} onValueChange={(value) => switchRule(value as FeedbackRule)} className="gap-3 sm:flex sm:gap-8">
            <div className="flex items-center gap-2">
              <RadioGroupItem value="server" id="rule-server" />
              <Label htmlFor="rule-server" className="cursor-pointer text-sm normal-case tracking-normal text-foreground">
                Tuned on validation speakers (Sprint 11)
              </Label>
            </div>
            <div className="flex items-center gap-2">
              <RadioGroupItem value="v1" id="rule-v1" />
              <Label htmlFor="rule-v1" className="cursor-pointer text-sm normal-case tracking-normal text-foreground">
                Original defaults (Sprint 9)
              </Label>
            </div>
          </RadioGroup>
        </fieldset>
      )}

      <p className="mt-6 rounded-md border border-border bg-card px-5 py-4 tabular-nums" data-testid="feedback-summary">
        <strong className="text-2xl text-practice">{practiceWords}</strong> of {result.words.length} words need practice ·{" "}
        <strong className="text-2xl text-mostly">{flagged}</strong> sounds might need practice
        {expertLow !== null && (
          <>
            {" "}
            · experts scored <strong className="text-2xl text-chart-1">{expertLow}</strong> {expertLow === 1 ? "word" : "words"} below 7
          </>
        )}
      </p>

      <h3 className="mb-3 mt-12 text-sm font-semibold uppercase tracking-[0.2em]">Word by word</h3>
      {audio && (
        <Waveform
          blob={audio}
          words={result.words}
          cuts={cuts}
          selectedIndex={selectedIndex}
          onSelect={setSelectedIndex}
          expertWords={expert?.expert_words}
        />
      )}
      <p className="mt-3 max-w-3xl text-sm text-muted-foreground">
        Select a word to see its sounds. The label under each word is its rating (clear, mostly clear or needs practice), not a button.
      </p>
      <WordTimeline words={result.words} selectedIndex={selectedIndex} onSelect={setSelectedIndex} cuts={cuts} expertWords={expert?.expert_words} />
      {selectedWord && (
        <WordDetail
          word={selectedWord}
          cuts={cuts}
          threshold={threshold}
          expertPhones={selectedIndex !== null ? expert?.expert_words[selectedIndex]?.phones : null}
        />
      )}

      {result.baseline && <Comparison result={result} baseline={result.baseline} cuts={cuts} threshold={threshold} />}

      <div className="mt-12 grid gap-2 border-t border-border pt-8">
        <Label htmlFor="sound-sensitivity">Sound sensitivity</Label>
        <input
          className="my-3 w-full"
          id="sound-sensitivity"
          type="range"
          min={0.001}
          max={0.5}
          step={0.001}
          value={threshold}
          onChange={(event) => change(Number(event.target.value))}
          aria-valuetext={`flag a sound when its mispronunciation probability is above ${threshold.toFixed(3)}`}
        />
        <span className="text-sm text-muted-foreground">Further left flags more sounds, including some that are fine. Further right flags fewer and misses more.</span>
        <span className="text-sm tabular-nums text-foreground" data-testid="sensitivity-readout">
          Flagging sounds above {threshold.toFixed(3)}: {flagged} flagged. The highest value in this recording is {highest.toFixed(3)}.
        </span>
      </div>

      <p className="mt-12 max-w-[60ch] border-l-2 border-border pl-4 text-sm text-muted-foreground">
        These scores are estimates to help you practise, not a grade. Word and sound feedback is less reliable than the overall scores, so use it as a
        guide.
      </p>
    </section>
  );
}
