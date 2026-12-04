import { useEffect, useRef, useState } from "react";
import type { DemoWord, WordFeedback } from "../api/types";
import { decodeMono, encodeWav, peaks, type DecodedAudio } from "../audio/playable";
import { Button } from "@/components/ui/button";
import { BAND_LABEL, wordBand, type Band, type BandCuts } from "../scoring/bands";

const BUCKETS = 220;
const VIEW_W = 1000;
const VIEW_H = 120;
const MID = VIEW_H / 2;

interface Props {
  blob: Blob;
  words: WordFeedback[];
  cuts: BandCuts;
  selectedIndex: number | null;
  /** Overrides the score-only band, for a view that also counts flagged sounds. */
  bandOf?: (word: WordFeedback) => Band;
  onSelect: (index: number) => void;
  /** Expert word scores, shown under each word when the clip has them (demo mode). */
  expertWords?: DemoWord[] | null;
  /** Wording for the bands in each word's accessible name. */
  labels?: Record<Band, string>;
  /** Injected in tests; the browser's Web Audio decoder otherwise. */
  decode?: (blob: Blob) => Promise<DecodedAudio>;
}

type State = { status: "loading" } | { status: "ready"; bars: number[]; durationS: number; url: string } | { status: "failed" };

/** The recording's waveform with each word's span marked in its band colour. Selecting a word plays just that word. */
export function Waveform({ blob, words, cuts, selectedIndex, onSelect, expertWords, labels = BAND_LABEL, decode = decodeMono, bandOf }: Props) {
  const statusOf = (word: WordFeedback) => (bandOf ? bandOf(word) : wordBand(word.accuracy, cuts));
  const [state, setState] = useState<State>({ status: "loading" });
  const [playhead, setPlayhead] = useState<number | null>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const stopAt = useRef<number | null>(null);
  const frame = useRef<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    let url: string | null = null;
    setState({ status: "loading" });
    decode(blob)
      .then((decoded) => {
        if (cancelled) return;
        url = URL.createObjectURL(encodeWav(decoded.samples, decoded.sampleRate));
        setState({ status: "ready", bars: peaks(decoded.samples, BUCKETS), durationS: decoded.durationS, url });
      })
      .catch(() => !cancelled && setState({ status: "failed" }));
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [blob, decode]);

  useEffect(
    () => () => {
      if (frame.current !== null) cancelAnimationFrame(frame.current);
    },
    [],
  );

  if (state.status === "failed") return null;
  if (state.status === "loading") return <p className="my-3 text-sm text-muted-foreground">Drawing the waveform…</p>;

  const { bars, durationS, url } = state;
  const x = (seconds: number) => (Math.max(0, Math.min(seconds, durationS)) / durationS) * VIEW_W;
  const pct = (seconds: number) => `${(x(seconds) / VIEW_W) * 100}%`;

  const tick = () => {
    const element = audio.current;
    if (!element) return;
    if (stopAt.current !== null && element.currentTime >= stopAt.current) {
      element.pause();
    }
    if (element.paused) {
      stopAt.current = null;
      setPlayhead(null);
      frame.current = null;
      return;
    }
    setPlayhead(element.currentTime);
    frame.current = requestAnimationFrame(tick);
  };

  const play = (start: number, end: number | null) => {
    const element = audio.current;
    if (!element) return;
    element.currentTime = start;
    stopAt.current = end;
    const started = element.play();
    if (started) started.catch(() => setPlayhead(null));
    if (frame.current === null) frame.current = requestAnimationFrame(tick);
  };

  const choose = (index: number) => {
    onSelect(index);
    const word = words[index];
    play(Math.max(0, word.start - 0.05), word.end + 0.05);
  };

  return (
    <figure className="my-4" aria-label="Waveform of the recording">
      <div className="waveform-plot">
        <svg viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} preserveAspectRatio="none" aria-hidden="true">
          {words.map((word, index) => (
            <rect
              key={`span-${index}`}
              className="waveform-span"
              data-band={statusOf(word)}
              data-selected={selectedIndex === index}
              x={x(word.start)}
              y={0}
              width={Math.max(x(word.end) - x(word.start), 2)}
              height={VIEW_H}
            />
          ))}
          {bars.map((value, index) => {
            const h = Math.max(1, value * (MID - 6));
            return (
              <rect key={index} className="waveform-bar" x={(index * VIEW_W) / BUCKETS} y={MID - h} width={(VIEW_W / BUCKETS) * 0.7} height={2 * h} />
            );
          })}
          {playhead !== null && <line className="waveform-playhead" x1={x(playhead)} x2={x(playhead)} y1={0} y2={VIEW_H} />}
        </svg>
      </div>
      <div className="waveform-words">
        {words.map((word, index) => {
          const band = statusOf(word);
          const expert = expertWords?.[index]?.accuracy;
          return (
            <button
              key={`${word.text}-${index}`}
              type="button"
              className="waveform-word"
              data-band={band}
              aria-pressed={selectedIndex === index}
              style={{ left: pct(word.start), width: pct(word.end - word.start + 0) }}
              onClick={() => choose(index)}
              aria-label={`Play ${word.text} (${labels[band]})`}
            >
              <span className="waveform-word-text">{word.text}</span>
              {expert != null && <span className="waveform-word-expert">exp. {expert.toFixed(0)}</span>}
            </button>
          );
        })}
      </div>
      <figcaption className="mt-3 flex flex-wrap items-center gap-3">
        <Button type="button" variant="outline" size="sm" onClick={() => play(0, null)}>
          Play recording
        </Button>
        <span className="text-sm text-muted-foreground">Select a word under the waveform to hear just that word.</span>
      </figcaption>
      <audio ref={audio} src={url} preload="auto" onPause={() => setPlayhead(null)} />
    </figure>
  );
}
