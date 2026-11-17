import { useEffect, useState } from "react";
import { ApiError, fetchPrompts } from "../api/client";
import type { Prompt } from "../api/types";

export type PromptsState =
  | { status: "loading" }
  | { status: "ready"; prompts: Prompt[] }
  | { status: "failed"; error: ApiError };

export function usePrompts(): PromptsState {
  const [state, setState] = useState<PromptsState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    fetchPrompts()
      .then((prompts) => !cancelled && setState({ status: "ready", prompts }))
      .catch((error: ApiError) => !cancelled && setState({ status: "failed", error }));
    return () => {
      cancelled = true;
    };
  }, []);

  return state;
}
