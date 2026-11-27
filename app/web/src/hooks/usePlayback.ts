import { useEffect, useState } from "react";
import { toPlayable, type Playable } from "../audio/playable";

export type Playback =
  | { status: "none" }
  | { status: "preparing" }
  | { status: "ready"; playable: Playable }
  | { status: "failed" };

/** Prepares a recording for playback; the URL is released when the recording changes or the component unmounts. */
export function usePlayback(blob: Blob | null): Playback {
  const [state, setState] = useState<Playback>({ status: "none" });

  useEffect(() => {
    if (!blob) {
      setState({ status: "none" });
      return undefined;
    }

    let cancelled = false;
    let createdUrl: string | null = null;
    setState({ status: "preparing" });

    toPlayable(blob)
      .then((playable) => {
        if (cancelled) {
          URL.revokeObjectURL(playable.url);
          return;
        }
        createdUrl = playable.url;
        setState({ status: "ready", playable });
      })
      .catch(() => {
        if (!cancelled) setState({ status: "failed" });
      });

    return () => {
      cancelled = true;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [blob]);

  return state;
}
