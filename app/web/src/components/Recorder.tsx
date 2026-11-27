import { usePlayback } from "../hooks/usePlayback";
import { MAX_RECORDING_S, type Recorder as RecorderState } from "../hooks/useRecorder";

interface Props {
  recorder: RecorderState;
  analysing: boolean;
  onSubmit: () => void;
}

const MICROPHONE_HELP: Partial<Record<RecorderState["status"], string>> = {
  denied: "The browser blocked the microphone. Allow microphone access for this page, then try again.",
  empty:
    "No sound was captured. Check that the right microphone is selected in your browser and in your computer's sound settings, then record again.",
  unsupported: "This browser cannot record audio. Use a recent version of Chrome, Edge or Safari.",
};

export function Recorder({ recorder, analysing, onSubmit }: Props) {
  const { status, elapsedS, recording, start, stop, reset } = recorder;
  const playback = usePlayback(status === "ready" && recording ? recording.blob : null);
  const seconds = playback.status === "ready" ? playback.playable.durationS : elapsedS;

  return (
    <section aria-labelledby="record-heading" className="recorder">
      <h2 id="record-heading" className="visually-hidden">
        Record
      </h2>

      {(status === "idle" || status === "denied" || status === "empty") && (
        <button type="button" className="primary" onClick={start}>
          Record
        </button>
      )}

      {status === "recording" && (
        <>
          <button type="button" className="primary recording" onClick={stop}>
            Stop
          </button>
          <p role="timer" className="elapsed">
            Recording {elapsedS.toFixed(1)} s of {MAX_RECORDING_S} s
          </p>
        </>
      )}

      {status === "ready" && recording && (
        <>
          <p className="elapsed">Recorded {seconds.toFixed(1)} s</p>
          {playback.status === "preparing" && <p className="hint">Preparing playback…</p>}
          {playback.status === "ready" && (
            <audio controls preload="auto" src={playback.playable.url} aria-label="Your recording" />
          )}
          {playback.status === "failed" && (
            <>
              <audio controls src={recording.url} aria-label="Your recording" />
              <p className="hint">Playback may not work in this browser. You can still get feedback.</p>
            </>
          )}
          <div className="row">
            <button type="button" className="primary" disabled={analysing} onClick={onSubmit}>
              {analysing ? "Checking…" : "Get feedback"}
            </button>
            <button type="button" className="secondary" disabled={analysing} onClick={reset}>
              Record again
            </button>
          </div>
        </>
      )}

      {MICROPHONE_HELP[status] && (
        <p role="alert" className="notice">
          {MICROPHONE_HELP[status]}
        </p>
      )}
    </section>
  );
}
