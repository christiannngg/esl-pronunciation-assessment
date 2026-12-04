import { ArrowRight, Check, Minus, TriangleAlert } from "lucide-react";
import { useState } from "react";
import type { Assessment, PhoneFeedback, WordFeedback } from "../api/types";
import { WARNING_COPY } from "../copy/errors";
import { describeSound } from "../copy/sounds";
import { DEFAULT_CUTS, type Band, type BandCuts } from "../scoring/bands";
import { LEARNER_BAND_LABEL, SCORE_LEVELS, SKILLS, displayScore, scoreLevel } from "../scoring/levels";
import { wordStatus } from "../scoring/wordStatus";
import { Alert } from "@/components/ui/alert";
import { Card, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { Waveform } from "./Waveform";
import { WordTimeline } from "./WordTimeline";

interface Props {
  result: Assessment;
  /** The recording that was scored, so each word can be played back. */
  audio?: Blob | null;
  /** The learner's previous try at the same sentence, when there is one. */
  previous?: Assessment | null;
}

const TEXT: Record<Band, string> = { clear: "text-clear", mostly: "text-mostly", practice: "text-practice" };
const BG: Record<Band, string> = { clear: "bg-clear", mostly: "bg-mostly", practice: "bg-practice" };
const GLOW: Record<Band, string> = {
  clear: "shadow-[0_0_14px_var(--clear)]",
  mostly: "shadow-[0_0_14px_var(--mostly)]",
  practice: "shadow-[0_0_14px_var(--practice)]",
};

function cutsOf(result: Assessment): BandCuts {
  return result.decision ? { practiceBelow: result.decision.practice_below, clearFrom: result.decision.clear_from } : DEFAULT_CUTS;
}

/** Overall result in one number, one colour and one sentence, on a scale that shows where the number sits. */
function ScoreHero({ result }: { result: Assessment }) {
  const level = scoreLevel(result.sentence.total);
  const shown = displayScore(result.sentence.total);
  const cuts = cutsOf(result);
  const wordsClear = result.words.filter((word) => wordStatus(word, cuts) === "clear").length;
  const soundsToPractice = result.words.reduce((total, word) => total + word.phones.filter((phone) => phone.flagged).length, 0);
  return (
    <Card className="border-foreground/30">
      <CardContent className="grid gap-8 md:grid-cols-[auto_1fr] md:items-center">
        <div className="flex items-end gap-3" role="img" aria-label={`Overall score ${shown} out of 10: ${level.label}`}>
          <span className={cn("text-8xl font-extrabold leading-none tabular-nums", TEXT[level.band])} data-testid="learner-overall">
            {shown}
          </span>
          <span className="pb-2 text-2xl text-muted-foreground">/ 10</span>
        </div>
        <div>
          <p className={cn("m-0 text-2xl font-bold uppercase tracking-[0.12em]", TEXT[level.band])} data-testid="learner-level">
            {level.label}
          </p>
          <p className="mb-6 mt-1 text-lg">{level.meaning}</p>
          <ScoreScale value={shown} />
          <p className="mb-0 mt-4 max-w-[52ch] text-sm text-muted-foreground" data-testid="overall-note">
            This overall score judges the whole sentence together. It is not an average of the three scores below, so it can be a little higher or lower.
          </p>
          <dl className="mt-6 flex flex-wrap gap-x-10 gap-y-3">
            <div>
              <dt className="text-[0.68rem] font-semibold uppercase tracking-[0.18em] text-muted-foreground">Words that were clear</dt>
              <dd className="m-0 text-xl font-bold tabular-nums">
                <span className="text-clear">{wordsClear}</span> of {result.words.length}
              </dd>
            </div>
            <div>
              <dt className="text-[0.68rem] font-semibold uppercase tracking-[0.18em] text-muted-foreground">Sounds to practice</dt>
              <dd className="m-0 text-xl font-bold tabular-nums">
                <span className={soundsToPractice > 0 ? "text-practice" : "text-clear"}>{soundsToPractice}</span>
              </dd>
            </div>
          </dl>
        </div>
      </CardContent>
    </Card>
  );
}

/** 0 to 10 in three coloured stretches (red, amber, green) with a marker on the learner's score. */
function ScoreScale({ value }: { value: number }) {
  return (
    <div aria-hidden="true">
      <div className="relative">
        <div className="flex h-3 overflow-hidden rounded-full">
          <div className="bg-practice/45" style={{ width: "50%" }} />
          <div className="bg-mostly/45" style={{ width: "30%" }} />
          <div className="bg-clear/45" style={{ width: "20%" }} />
        </div>
        <div className="absolute -top-1.5 h-6 w-[3px] -translate-x-1/2 rounded-full bg-white shadow-[0_0_10px_#fff]" style={{ left: `${value * 10}%` }} />
      </div>
      <div className="relative mt-2 h-4 text-[0.7rem] tabular-nums text-muted-foreground">
        {[0, 5, 8, 10].map((tick) => (
          <span key={tick} className="absolute -translate-x-1/2" style={{ left: `${tick * 10}%` }}>
            {tick}
          </span>
        ))}
      </div>
    </div>
  );
}

/** Sounds, smoothness and melody, each with its number, its level and the question it answers. */
function Skills({ result }: { result: Assessment }) {
  return (
    <section aria-label="Your scores in detail" className="mt-8">
      <h3 className="mb-3 text-sm font-semibold uppercase tracking-[0.2em]">Your scores in detail</h3>
      <div className="grid gap-4 sm:grid-cols-3">
        {SKILLS.map((skill) => {
          const value = result.sentence[skill.key];
          const level = scoreLevel(value);
          return (
            <Card key={skill.key} data-testid={`skill-${skill.key}`}>
              <CardContent className="p-5">
                <p className="m-0 text-[0.72rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">{skill.label}</p>
                <p className="m-0 mt-2 flex items-end gap-2">
                  <span className={cn("text-5xl font-extrabold leading-none tabular-nums", TEXT[level.band])}>{displayScore(value)}</span>
                  <span className="pb-1 text-sm text-muted-foreground">/ 10</span>
                </p>
                <div className="my-3 h-1.5 overflow-hidden rounded-full bg-white/10" aria-hidden="true">
                  <div className={cn("h-full rounded-full", BG[level.band], GLOW[level.band])} style={{ width: `${displayScore(value) * 10}%` }} />
                </div>
                <p className={cn("m-0 text-sm font-semibold", TEXT[level.band])}>{level.label}</p>
                <p className="m-0 mt-1 text-sm text-muted-foreground">{skill.question}</p>
              </CardContent>
            </Card>
          );
        })}
      </div>
    </section>
  );
}

function flaggedPhones(word: WordFeedback): PhoneFeedback[] {
  return word.phones.filter((phone) => phone.flagged);
}

function heardText(phone: PhoneFeedback): string | null {
  if (phone.heard_outcome === "substitution") return phone.heard ? `We may have heard ${describeSound(phone.heard).text}` : "We may have heard a different sound";
  if (phone.heard_outcome === "deletion") return "This sound may have been left out";
  return null;
}

const WHOLE_WORD_NOTE = "This word could be clearer, but we can’t tell which sound. Say the whole word again.";

/** The words to work on first (at most three), with the sound in each that needs the work. */
function PracticeFirst({ result, onSelect }: { result: Assessment; onSelect: (index: number) => void }) {
  const cuts = cutsOf(result);
  const candidates = result.words
    .map((word, index) => ({ word, index }))
    .filter(({ word }) => wordStatus(word, cuts) !== "clear")
    // red words before amber ones, then the lowest score first
    .sort((a, b) => Number(wordStatus(b.word, cuts) === "practice") - Number(wordStatus(a.word, cuts) === "practice") || a.word.accuracy - b.word.accuracy)
    .slice(0, 3);

  if (candidates.length === 0) {
    return (
      <Alert role="status" className="mt-8 border-clear/50 border-l-clear bg-clear/10">
        <p className="m-0 flex items-center gap-2 font-semibold text-clear">
          <Check aria-hidden="true" className="size-4" /> No words need practice this time.
        </p>
        <p className="m-0 mt-1 text-muted-foreground">Try another sentence, or say this one again to keep it fresh.</p>
      </Alert>
    );
  }
  return (
    <section aria-label="Practice these first" className="mt-8">
      <h3 className="mb-3 text-sm font-semibold uppercase tracking-[0.2em]">Practice these first</h3>
      <ol className="m-0 grid list-none gap-3 p-0">
        {candidates.map(({ word, index }) => {
          const band = wordStatus(word, cuts);
          const sounds = flaggedPhones(word);
          return (
            <li key={`${word.text}-${index}`}>
              <button
                type="button"
                onClick={() => onSelect(index)}
                className="flex w-full flex-col gap-2 rounded-md border border-border border-l-4 bg-card p-4 text-left transition-colors hover:bg-accent"
                data-band={band}
                style={{ borderLeftColor: `var(--${band})` }}
              >
                <span className="text-2xl font-bold">{word.text}</span>
                {sounds.length > 0 ? (
                  sounds.map((phone, i) => (
                    <span key={`${phone.phone}-${i}`} className="text-base">
                      Practice the <strong className="text-practice">{describeSound(phone.phone).spell}</strong> sound, as in “{describeSound(phone.phone).text.split("“")[1]?.replace("”", "") ?? phone.phone}”.
                      {heardText(phone) && <span className="mt-0.5 block text-sm text-mostly">{heardText(phone)}.</span>}
                    </span>
                  ))
                ) : (
                  <span className="text-base text-muted-foreground">{WHOLE_WORD_NOTE}</span>
                )}
              </button>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

/** Each sound of the chosen word: good, or one to practice. */
function SoundsOfWord({ word, status }: { word: WordFeedback; status: Band }) {
  // The word scored low but no sound was flagged: the sounds cannot be called good.
  const unsure = status !== "clear" && flaggedPhones(word).length === 0;
  return (
    <section aria-label={`Sounds in ${word.text}`} className="mt-5 border-t border-border pt-5">
      <h4 className="mb-3 text-2xl font-bold">{word.text}</h4>
      {unsure && <p className="mb-3 mt-0 text-sm text-mostly">{WHOLE_WORD_NOTE}</p>}
      <ul className="m-0 flex list-none flex-wrap gap-3 p-0">
        {word.phones.map((phone, index) => {
          const sound = describeSound(phone.phone);
          const heard = phone.flagged ? heardText(phone) : null;
          return (
            <li
              key={`${phone.phone}-${index}`}
              className={cn(
                "flex min-w-[8rem] flex-col gap-1 rounded-md border px-4 py-3",
                phone.flagged ? "border-practice/70 bg-practice/10" : unsure ? "border-border bg-card" : "border-clear/40 bg-clear/5",
              )}
            >
              <span className="text-xl font-bold">{sound.spell}</span>
              <span className={cn("flex items-center gap-1.5 text-sm font-semibold", phone.flagged ? "text-practice" : unsure ? "text-muted-foreground" : "text-clear")}>
                {phone.flagged ? <TriangleAlert aria-hidden="true" className="size-4" /> : unsure ? <Minus aria-hidden="true" className="size-4" /> : <Check aria-hidden="true" className="size-4" />}
                {phone.flagged ? "Practice this sound" : unsure ? "Not sure" : "Good"}
              </span>
              {heard && <span className="max-w-[12rem] text-xs text-mostly">{heard}</span>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function WordStrip({ result, label }: { result: Assessment; label: string }) {
  const cuts = cutsOf(result);
  return (
    <div>
      <p className="m-0 mb-2 text-[0.68rem] font-semibold uppercase tracking-[0.18em] text-muted-foreground">{label}</p>
      <ul className="m-0 flex list-none flex-wrap gap-1 p-0">
        {result.words.map((word, index) => {
          const band = wordStatus(word, cuts);
          return (
            <li key={`${word.text}-${index}`} data-band={band} className="rounded-sm border-t-4 border-[var(--band)] bg-card px-2 py-1 text-sm font-semibold">
              {word.text} <span className="sr-only">({LEARNER_BAND_LABEL[band]})</span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

/** The last try next to this one, so a learner can see the change. */
function TryAgain({ before, after }: { before: Assessment; after: Assessment }) {
  const was = displayScore(before.sentence.total);
  const now = displayScore(after.sentence.total);
  const change = now - was;
  const tone: Band = change > 0 ? "clear" : change < 0 ? "practice" : "mostly";
  return (
    <section aria-label="Compared with your last try" className="mt-8" data-testid="try-again">
      <h3 className="mb-3 text-sm font-semibold uppercase tracking-[0.2em]">Compared with your last try</h3>
      <Card>
        <CardContent className="grid gap-6">
          <p className="m-0 flex flex-wrap items-center gap-4 text-xl font-bold tabular-nums">
            <span className={TEXT[scoreLevel(was).band]}>{was}</span>
            <ArrowRight aria-hidden="true" className="size-5 text-muted-foreground" />
            <span className={TEXT[scoreLevel(now).band]}>{now}</span>
            <span className={cn("text-base", TEXT[tone])}>
              {change > 0 ? `Better: up ${change}` : change < 0 ? `Down ${-change}. Try once more.` : "Same score. Keep going."}
            </span>
          </p>
          <div className="grid gap-4 sm:grid-cols-2">
            <WordStrip result={before} label="Last try" />
            <WordStrip result={after} label="This try" />
          </div>
        </CardContent>
      </Card>
    </section>
  );
}

/** What the colours, numbers and marks mean. Always on the page, so nothing has to be guessed. */
function Legend() {
  return (
    <section aria-label="How to read your results" className="mt-12">
      <h3 className="mb-3 text-sm font-semibold uppercase tracking-[0.2em]">How to read your results</h3>
      <Card>
        <CardContent className="grid gap-8 md:grid-cols-3">
          <div>
            <h4 className="m-0 mb-3 text-[0.72rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Overall and detail scores, out of 10</h4>
            <ul className="m-0 grid list-none gap-3 p-0">
              {SCORE_LEVELS.map((level) => (
                <li key={level.band} className="grid grid-cols-[0.75rem_1fr] gap-x-3">
                  <span className={cn("mt-1.5 size-3 rounded-full", BG[level.band])} aria-hidden="true" />
                  <span>
                    <strong className={TEXT[level.band]}>{level.label}</strong> <span className="text-sm text-muted-foreground">({level.range})</span>
                    <span className="block text-sm text-muted-foreground">{level.meaning}</span>
                  </span>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <h4 className="m-0 mb-3 text-[0.72rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Word colours</h4>
            <ul className="m-0 grid list-none gap-3 p-0">
              <li className="grid grid-cols-[0.75rem_1fr] gap-x-3">
                <span className="mt-1.5 size-3 bg-clear" aria-hidden="true" />
                <span><strong className="text-clear">Clear</strong><span className="block text-sm text-muted-foreground">No sounds to work on.</span></span>
              </li>
              <li className="grid grid-cols-[0.75rem_1fr] gap-x-3">
                <span className="mt-1.5 size-3 bg-mostly" aria-hidden="true" />
                <span><strong className="text-mostly">Almost there</strong><span className="block text-sm text-muted-foreground">A sound or the whole word could be clearer.</span></span>
              </li>
              <li className="grid grid-cols-[0.75rem_1fr] gap-x-3">
                <span className="mt-1.5 size-3 bg-practice" aria-hidden="true" />
                <span><strong className="text-practice">Needs practice</strong><span className="block text-sm text-muted-foreground">Worth another try: both the word and a sound in it.</span></span>
              </li>
            </ul>
          </div>
          <div>
            <h4 className="m-0 mb-3 text-[0.72rem] font-semibold uppercase tracking-[0.2em] text-muted-foreground">Sounds</h4>
            <ul className="m-0 grid list-none gap-3 p-0 text-sm">
              <li className="flex gap-2"><Check aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-clear" /><span><strong className="text-clear">Good</strong><span className="block text-muted-foreground">This sound was fine.</span></span></li>
              <li className="flex gap-2"><TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-practice" /><span><strong className="text-practice">Practice this sound</strong><span className="block text-muted-foreground">Say it again, slowly.</span></span></li>
              <li className="flex gap-2"><Minus aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted-foreground" /><span><strong className="text-muted-foreground">Not sure</strong><span className="block text-muted-foreground">The word could be clearer, but no one sound stood out.</span></span></li>
              <li className="flex gap-2"><span className="mt-0.5 size-4 shrink-0 text-center font-bold text-mostly" aria-hidden="true">?</span><span><strong className="text-mostly">We may have heard…</strong><span className="block text-muted-foreground">Our best guess of what we heard instead. It can be wrong.</span></span></li>
            </ul>
          </div>
        </CardContent>
      </Card>
      <p className="mt-4 max-w-[60ch] border-l-2 border-border pl-4 text-sm text-muted-foreground">
        These scores are estimates to help you practice, not a grade. Word and sound feedback is less reliable than the overall score, so use it as a guide.
      </p>
    </section>
  );
}

/** The learner view of a result: one clear score, what to work on, and how to read all of it. */
export function LearnerResults({ result, audio, previous }: Props) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const cuts = cutsOf(result);
  const selectedWord = selectedIndex === null ? null : result.words[selectedIndex];
  const bandOf = (word: WordFeedback) => wordStatus(word, cuts);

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

      <ScoreHero result={result} />
      <Skills result={result} />
      {previous && <TryAgain before={previous} after={result} />}
      <PracticeFirst result={result} onSelect={setSelectedIndex} />

      <h3 className="mb-3 mt-12 text-sm font-semibold uppercase tracking-[0.2em]">Word by word</h3>
      {audio && (
        <Waveform blob={audio} words={result.words} cuts={cuts} selectedIndex={selectedIndex} onSelect={setSelectedIndex} labels={LEARNER_BAND_LABEL} bandOf={bandOf} />
      )}
      <p className="mt-3 max-w-3xl text-sm text-muted-foreground">Tap a word to hear it and see its sounds.</p>
      <WordTimeline words={result.words} selectedIndex={selectedIndex} onSelect={setSelectedIndex} cuts={cuts} labels={LEARNER_BAND_LABEL} showScores={false} bandOf={bandOf} />
      {selectedWord && <SoundsOfWord word={selectedWord} status={wordStatus(selectedWord, cuts)} />}

      <Legend />
    </section>
  );
}
