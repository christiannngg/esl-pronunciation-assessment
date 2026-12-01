import { useCallback, useRef, useState } from "react";
import { ApiError, assess, type AssessOptions } from "../api/client";
import type { Assessment } from "../api/types";

export type AssessmentState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "done"; result: Assessment }
  | { status: "failed"; error: ApiError };

const IDLE: AssessmentState = { status: "idle" };

export function useAssessment() {
  const [state, setState] = useState<AssessmentState>(IDLE);
  // Lets a slow response be ignored after the learner has moved on.
  const latestRequest = useRef(0);

  const submit = useCallback(async (recording: Blob, promptId: string, options?: AssessOptions) => {
    const requestId = ++latestRequest.current;
    setState({ status: "loading" });
    try {
      const result = await assess(recording, promptId, options);
      if (requestId === latestRequest.current) setState({ status: "done", result });
    } catch (error) {
      if (requestId !== latestRequest.current) return;
      const apiError = error instanceof ApiError ? error : new ApiError("unexpected_error", "Something went wrong.");
      setState({ status: "failed", error: apiError });
    }
  }, []);

  const reset = useCallback(() => {
    latestRequest.current++;
    setState(IDLE);
  }, []);

  return { state, submit, reset };
}
