import { ApiError, SERVER_UNREACHABLE } from "../api/client";

export interface ErrorCopy {
  title: string;
  advice: string;
}

/** Turns an API error into what went wrong and what to do next. */
export function describeError(error: ApiError): ErrorCopy {
  switch (error.code) {
    case "alignment_failed":
      return {
        title: "We couldn't match your recording to the sentence.",
        advice: "Read the whole sentence exactly as written, with no extra words before or after, then record again.",
      };
    case "invalid_audio":
      return { title: error.message, advice: "Record again in a quiet place, close to the microphone." };
    case "upload_too_large":
      return { title: "The recording is too large.", advice: "Record the sentence again and stop when you finish." };
    case "compare_unavailable":
      return {
        title: "The comparison isn't available on this server.",
        advice: "Turn off \"Compare with traditional features\" and try again, or ask the person running the session to build the baseline model.",
      };
    case SERVER_UNREACHABLE:
      return {
        title: error.message,
        advice: "Start the backend with ./run_backend.sh, then try again.",
      };
    default:
      return { title: error.message, advice: "Try again. If it keeps happening, tell the person running the session." };
  }
}

export const WARNING_COPY: Record<string, string> = {
  audio_clipped: "Your recording was very loud and may be distorted. Move back from the microphone and try again for a better result.",
  poor_sentence_fit:
    "This recording may not match the sentence on screen, or the speech was hard to line up with it. Check that you read the sentence as shown. If you did, the scores below may be less reliable.",
};
