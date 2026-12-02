import { Loader2 } from "lucide-react";
import { useRef, type ChangeEvent } from "react";
import { usePlayback } from "../hooks/usePlayback";
import { Alert } from "@/components/ui/alert";
import { Mic, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { MAX_RECORDING_S, type Recorder as RecorderState } from "../hooks/useRecorder";

interface Props {
  recorder: RecorderState;
  analysing: boolean;
  onSubmit: () => void;
  /** Dev view: choose a file instead of recording. The learner view only records. */
  allowUpload?: boolean;
}

const MICROPHONE_HELP: Partial<Record<RecorderState["status"], string>> = {
  denied: "The browser blocked the microphone. Allow microphone access for this page, then try again.",
  empty:
    "No sound was captured. Check that the right microphone is selected in your browser and in your computer's sound settings, then record again.",
  unsupported: "This browser cannot record audio. Use a recent version of Chrome, Edge or Safari.",
};

export function Recorder({ recorder, analysing, onSubmit, allowUpload = true }: Props) {
  const { status, elapsedS, recording, start, loadFile, stop, reset } = recorder;
  const fileInput = useRef<HTMLInputElement>(null);
  const onFileChosen = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = ""; // lets the same file be chosen again
    if (file) loadFile(file);
  };
  const canChooseFile = status !== "recording";
  const playback = usePlayback(status === "ready" && recording ? recording.blob : null);
  const seconds = playback.status === "ready" ? playback.playable.durationS : elapsedS;

  return (
    <section aria-labelledby="record-heading" className="my-10 flex flex-col items-start gap-4">
      <h2 id="record-heading" className="sr-only">
        Record
      </h2>

      {(status === "idle" || status === "denied" || status === "empty") && (
        <div className="flex items-center gap-5">
          <button
            type="button"
            aria-label="Record"
            onClick={start}
            className="flex size-20 items-center justify-center rounded-full bg-destructive text-white shadow-[0_0_28px_rgba(255,59,78,0.45)] outline-none transition-transform hover:scale-105 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            <Mic aria-hidden="true" className="size-9" strokeWidth={2.25} />
          </button>
          <span className="text-xs font-semibold uppercase tracking-[0.22em] text-muted-foreground" aria-hidden="true">
            Tap to record
          </span>
        </div>
      )}

      <input
        ref={fileInput}
        type="file"
        accept="audio/*,.wav,.mp3,.m4a,.webm,.ogg,.flac"
        className="sr-only"
        aria-label="Audio file to upload"
        tabIndex={-1}
        onChange={onFileChosen}
      />

      {status === "recording" && (
        <>
          <div className="flex items-center gap-5">
            <button
              type="button"
              aria-label="Stop"
              onClick={stop}
              className="relative flex size-20 items-center justify-center rounded-full bg-destructive text-white shadow-[0_0_28px_rgba(255,59,78,0.55)] outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
            >
              <span className="absolute inset-0 animate-ping rounded-full bg-destructive/40" aria-hidden="true" />
              <Square aria-hidden="true" className="relative size-7 fill-current" />
            </button>
            <span className="text-xs font-semibold uppercase tracking-[0.22em] text-muted-foreground" aria-hidden="true">
              Tap to stop
            </span>
          </div>
          <p role="timer" className="text-sm uppercase tracking-[0.18em] text-destructive tabular-nums">
            Recording {elapsedS.toFixed(1)} s of {MAX_RECORDING_S} s
          </p>
        </>
      )}

      {status === "ready" && recording && (
        <>
          <p className="text-sm uppercase tracking-[0.18em] text-muted-foreground tabular-nums">{recording.blob instanceof File ? recording.blob.name : "Recorded"} · {seconds.toFixed(1)} s</p>
          {playback.status === "preparing" && <p className="text-sm text-muted-foreground">Preparing playback…</p>}
          {playback.status === "ready" && (
            <audio controls preload="auto" src={playback.playable.url} aria-label="Your recording" className="w-full max-w-md" />
          )}
          {playback.status === "failed" && (
            <>
              <audio controls src={recording.url} aria-label="Your recording" className="w-full max-w-md" />
              <p className="text-sm text-muted-foreground">Playback may not work in this browser. You can still get feedback.</p>
            </>
          )}
          <div className="flex flex-wrap gap-3">
            <Button type="button" size="lg" disabled={analysing} onClick={onSubmit}>
              {analysing ? (
                <>
                  <Loader2 aria-hidden="true" className="size-4 animate-spin" /> Checking…
                </>
              ) : (
                "Get feedback"
              )}
            </Button>
            <Button type="button" size="lg" variant="outline" disabled={analysing} onClick={reset}>
              Record again
            </Button>
            {allowUpload && (
              <Button type="button" size="lg" variant="outline" disabled={analysing} onClick={() => fileInput.current?.click()}>
                Upload a different file
              </Button>
            )}
          </div>
        </>
      )}

      {allowUpload && status !== "ready" && (
        <Button type="button" variant="outline" disabled={!canChooseFile || analysing} onClick={() => fileInput.current?.click()}>
          Upload a recording
        </Button>
      )}

      {MICROPHONE_HELP[status] && (
        <Alert variant="warning">{MICROPHONE_HELP[status]}</Alert>
      )}
    </section>
  );
}
