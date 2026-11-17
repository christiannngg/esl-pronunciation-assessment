import { useEffect, useState } from "react";
import { ErrorNotice } from "./components/ErrorNotice";
import { PromptPicker } from "./components/PromptPicker";
import { Recorder } from "./components/Recorder";
import { Results } from "./components/Results";
import { useAssessment } from "./hooks/useAssessment";
import { usePrompts } from "./hooks/usePrompts";
import { useRecorder } from "./hooks/useRecorder";

export function App() {
  const prompts = usePrompts();
  const recorder = useRecorder();
  const assessment = useAssessment();
  const [promptId, setPromptId] = useState<string | null>(null);

  useEffect(() => {
    if (prompts.status === "ready") setPromptId((current) => current ?? prompts.prompts[0].id);
  }, [prompts]);

  const analysing = assessment.state.status === "loading";

  const selectPrompt = (id: string) => {
    recorder.reset();
    assessment.reset();
    setPromptId(id);
  };

  const submit = () => {
    if (recorder.recording && promptId) void assessment.submit(recorder.recording.blob, promptId);
  };

  return (
    <main>
      <h1>Pronunciation practice</h1>
      <p className="intro">Read the sentence aloud, record yourself, and see which words were clear.</p>

      {prompts.status === "loading" && <p role="status">Loading sentences…</p>}
      {prompts.status === "failed" && <ErrorNotice error={prompts.error} />}

      {prompts.status === "ready" && promptId && (
        <>
          <PromptPicker
            prompts={prompts.prompts}
            selectedId={promptId}
            disabled={recorder.status === "recording" || analysing}
            onSelect={selectPrompt}
          />
          <Recorder recorder={recorder} analysing={analysing} onSubmit={submit} />

          {analysing && (
            <p role="status" className="progress">
              Checking your pronunciation. This takes about five seconds.
            </p>
          )}
          {assessment.state.status === "failed" && <ErrorNotice error={assessment.state.error} />}
          {assessment.state.status === "done" && <Results result={assessment.state.result} />}
        </>
      )}
    </main>
  );
}
