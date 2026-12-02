import { useEffect, useRef, useState } from "react";
import { fetchDemoClips } from "./api/client";
import type { Assessment, DemoClip } from "./api/types";
import { ErrorNotice } from "./components/ErrorNotice";
import { LearnerResults } from "./components/LearnerResults";
import { PromptPicker } from "./components/PromptPicker";
import { Processing } from "./components/Processing";
import { Recorder } from "./components/Recorder";
import { ReplayDashboard } from "./components/ReplayDashboard";
import { Results } from "./components/Results";
import { useAssessment } from "./hooks/useAssessment";
import { usePrompts } from "./hooks/usePrompts";
import { useRecorder } from "./hooks/useRecorder";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";

type Mode = "learner" | "dev";

function initialMode(): Mode {
  try {
    return new URLSearchParams(window.location.search).get("view") === "dev" ? "dev" : "learner";
  } catch {
    return "learner";
  }
}

const STEPS = ["Read the sentence aloud", "Record yourself", "See your score and what to practice"];

export function App() {
  const [mode, setMode] = useState<Mode>(initialMode);
  const learner = mode === "learner";
  const changeMode = (next: Mode) => {
    setMode(next);
    try {
      const url = new URL(window.location.href);
      if (next === "dev") url.searchParams.set("view", "dev");
      else url.searchParams.delete("view");
      window.history.replaceState(null, "", url);
    } catch {
      /* the address bar is a convenience only */
    }
  };
  const prompts = usePrompts();
  const recorder = useRecorder();
  const assessment = useAssessment();
  const [promptId, setPromptId] = useState<string | null>(null);
  const [compare, setCompare] = useState(false);
  const [sensitivity, setSensitivity] = useState<number | null>(null);
  // The clip that produced the current feedback, for the waveform (a new take must not be drawn under old feedback).
  const [scoredBlob, setScoredBlob] = useState<Blob | null>(null);
  const [replaySensitivity, setReplaySensitivity] = useState<number | null>(null);
  // Demo mode (backend started with ESL_DEMO=1): the held-out replay tab. Absent otherwise.
  const [demoClips, setDemoClips] = useState<DemoClip[] | null>(null);
  const [view, setView] = useState<"practice" | "replay">("practice");

  useEffect(() => {
    let cancelled = false;
    void fetchDemoClips().then((clips) => !cancelled && setDemoClips(clips));
    return () => {
      cancelled = true;
    };
  }, []);

  // The replay sentences are in the server's bank in demo mode; the practice picker keeps to the normal ones.
  const demoIds = new Set((demoClips ?? []).map((clip) => clip.prompt_id));
  const practicePrompts = prompts.status === "ready" ? prompts.prompts.filter((prompt) => !demoIds.has(prompt.id)) : [];

  useEffect(() => {
    if (practicePrompts.length > 0)
      setPromptId((current) => (current && practicePrompts.some((p) => p.id === current) ? current : practicePrompts[0].id));
  }, [prompts, demoClips]);

  const analysing = assessment.state.status === "loading";

  // The last two results for the sentence in hand, so the learner can see the change between tries.
  const [attempts, setAttempts] = useState<{ current: Assessment | null; previous: Assessment | null }>({ current: null, previous: null });
  const lastSeen = useRef<Assessment | null>(null);
  useEffect(() => {
    if (assessment.state.status !== "done") return;
    const result = assessment.state.result;
    if (lastSeen.current === result) return;
    lastSeen.current = result;
    setAttempts((a) => ({ current: result, previous: a.current }));
  }, [assessment.state]);

  const selectPrompt = (id: string) => {
    recorder.reset();
    assessment.reset();
    setAttempts({ current: null, previous: null });
    setPromptId(id);
  };

  const submit = () => {
    if (!recorder.recording || !promptId) return;
    setScoredBlob(recorder.recording.blob);
    void assessment.submit(recorder.recording.blob, promptId, compare && !learner ? { compare: "baseline" } : undefined);
  };

  const practice = (
    <>
      {learner ? (
        <ol className="mb-10 grid list-none gap-3 p-0 sm:grid-cols-3" aria-label="How it works">
          {STEPS.map((text, i) => (
            <li key={text} className="flex items-center gap-3 border border-border p-4">
              <span className="text-3xl font-extrabold tabular-nums text-muted-foreground">{i + 1}</span>
              <span className="text-base font-semibold">{text}</span>
            </li>
          ))}
        </ol>
      ) : (
        <p className="mb-10 max-w-xl text-base text-muted-foreground">Read the sentence aloud, record yourself, and see which words were clear.</p>
      )}

      {prompts.status === "loading" && (
        <p role="status" className="text-muted-foreground">
          Loading sentences…
        </p>
      )}
      {prompts.status === "failed" && <ErrorNotice error={prompts.error} />}

      {prompts.status === "ready" && promptId && (
        <>
          <PromptPicker
            prompts={practicePrompts}
            selectedId={promptId}
            disabled={recorder.status === "recording" || analysing}
            onSelect={selectPrompt}
            simple={learner}
          />
          <Recorder recorder={recorder} analysing={analysing} onSubmit={submit} allowUpload={!learner} />
          {!learner && (
            <div className="mt-3 flex items-center gap-3">
              <Checkbox id="compare-baseline" checked={compare} disabled={analysing} onChange={(event) => setCompare(event.target.checked)} />
              <Label htmlFor="compare-baseline" className="cursor-pointer text-[0.78rem]">
                Compare with traditional features
              </Label>
            </div>
          )}

          {analysing && (
            <Processing label="Checking your pronunciation" detail="This takes about five seconds." />
          )}
          {assessment.state.status === "failed" && <ErrorNotice error={assessment.state.error} />}
          {assessment.state.status === "done" && learner && (
            <LearnerResults result={assessment.state.result} audio={scoredBlob} previous={attempts.previous} />
          )}
          {assessment.state.status === "done" && !learner && (
            <Results result={assessment.state.result} sensitivity={sensitivity} onSensitivityChange={setSensitivity} audio={scoredBlob} />
          )}
        </>
      )}
    </>
  );

  return (
    <div className="min-h-screen bg-background">
      <header className="border-b border-border">
        <div className={cn("mx-auto flex items-center justify-between px-5 py-4", view === "replay" && demoClips && !learner ? "max-w-6xl" : "max-w-4xl")}>
          <span className="text-xs font-bold uppercase tracking-[0.42em]">ESL&nbsp;/&nbsp;Pronunciation</span>
          <div role="group" aria-label="Choose view" className="flex border border-border text-[0.68rem] font-semibold uppercase tracking-[0.22em]">
            {(["learner", "dev"] as const).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                onClick={() => changeMode(m)}
                className={cn("px-4 py-2 transition-colors", mode === m ? "bg-foreground text-background" : "text-muted-foreground hover:text-foreground")}
              >
                {m === "learner" ? "Learner" : "Dev"}
              </button>
            ))}
          </div>
        </div>
      </header>
      <main className={cn("mx-auto px-5 pb-24 pt-12", view === "replay" && demoClips && !learner ? "max-w-6xl" : "max-w-4xl")}>
        <h1 className="mb-8 text-4xl font-extrabold uppercase leading-none tracking-[0.06em] sm:text-6xl">{learner ? "Practice your English" : "Pronunciation practice"}</h1>
        {demoClips && !learner ? (
          <Tabs value={view} onValueChange={(value) => setView(value as "practice" | "replay")}>
            <TabsList aria-label="Views" className="mb-10">
              <TabsTrigger value="practice">Practice</TabsTrigger>
              <TabsTrigger value="replay">Held-out replay</TabsTrigger>
            </TabsList>
            {/* Kept mounted while hidden, so switching tabs mid-demo does not throw away the replayed clips. */}
            <TabsContent value="replay" forceMount className="data-[state=inactive]:hidden">
              <ReplayDashboard clips={demoClips} sensitivity={replaySensitivity} onSensitivityChange={setReplaySensitivity} />
            </TabsContent>
            <TabsContent value="practice">{practice}</TabsContent>
          </Tabs>
        ) : (
          practice
        )}
      </main>
    </div>
  );
}
