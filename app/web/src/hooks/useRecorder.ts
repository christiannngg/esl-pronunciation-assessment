import { useCallback, useEffect, useRef, useState } from "react";

export const MAX_RECORDING_S = 18;

// Asking for data in slices avoids relying on one large flush when recording stops.
const CHUNK_INTERVAL_MS = 250;

// Chrome records WebM, Safari records MP4; the server decodes both.
const PREFERRED_MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];

export type RecorderStatus = "idle" | "recording" | "ready" | "denied" | "empty" | "unsupported";

export interface Recording {
  blob: Blob;
  url: string;
}

export interface Recorder {
  status: RecorderStatus;
  elapsedS: number;
  recording: Recording | null;
  start: () => Promise<void>;
  /** Uses an audio file chosen from disk in place of a microphone recording. */
  loadFile: (file: File) => void;
  stop: () => void;
  reset: () => void;
}

export function useRecorder(): Recorder {
  const [status, setStatus] = useState<RecorderStatus>(
    typeof MediaRecorder === "undefined" ? "unsupported" : "idle",
  );
  const [elapsedS, setElapsedS] = useState(0);
  const [recording, setRecording] = useState<Recording | null>(null);

  const mediaRecorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const timer = useRef<number | null>(null);

  const releaseMicrophone = useCallback(() => {
    if (timer.current !== null) window.clearInterval(timer.current);
    timer.current = null;
    stream.current?.getTracks().forEach((track) => track.stop());
    stream.current = null;
  }, []);

  const discardRecording = useCallback(() => {
    setRecording((previous) => {
      if (previous) URL.revokeObjectURL(previous.url);
      return null;
    });
  }, []);

  const stop = useCallback(() => {
    if (mediaRecorder.current?.state === "recording") mediaRecorder.current.stop();
  }, []);

  const start = useCallback(async () => {
    discardRecording();
    try {
      stream.current = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setStatus("denied");
      return;
    }

    const mimeType = PREFERRED_MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type));
    const recorder = new MediaRecorder(stream.current, mimeType ? { mimeType } : undefined);
    const chunks: Blob[] = [];

    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    };
    recorder.onstop = () => {
      releaseMicrophone();
      const blob = new Blob(chunks, { type: recorder.mimeType });
      if (blob.size === 0) {
        setStatus("empty");
        return;
      }
      setRecording({ blob, url: URL.createObjectURL(blob) });
      setStatus("ready");
    };

    mediaRecorder.current = recorder;
    recorder.start(CHUNK_INTERVAL_MS);
    setElapsedS(0);
    setStatus("recording");

    const startedAt = Date.now();
    timer.current = window.setInterval(() => {
      const seconds = (Date.now() - startedAt) / 1000;
      setElapsedS(seconds);
      if (seconds >= MAX_RECORDING_S) recorder.stop();
    }, 200);
  }, [discardRecording, releaseMicrophone]);

  const loadFile = useCallback(
    (file: File) => {
      if (mediaRecorder.current?.state === "recording") mediaRecorder.current.stop();
      releaseMicrophone();
      discardRecording();
      if (file.size === 0) {
        setStatus("empty");
        return;
      }
      setRecording({ blob: file, url: URL.createObjectURL(file) });
      setElapsedS(0);
      setStatus("ready");
    },
    [discardRecording, releaseMicrophone],
  );

  const reset = useCallback(() => {
    stop();
    releaseMicrophone();
    discardRecording();
    setElapsedS(0);
    setStatus(typeof MediaRecorder === "undefined" ? "unsupported" : "idle");
  }, [discardRecording, releaseMicrophone, stop]);

  useEffect(() => releaseMicrophone, [releaseMicrophone]);

  return { status, elapsedS, recording, start, loadFile, stop, reset };
}
