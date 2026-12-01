import type { ApiErrorBody, Assessment, Prompt } from "./types";

export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

export const SERVER_UNREACHABLE = "server_unreachable";

export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(SERVER_UNREACHABLE, `Cannot reach the practice server at ${API_URL}.`);
  }
  if (!response.ok) throw await toApiError(response);
  return response.json() as Promise<T>;
}

async function toApiError(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as ApiErrorBody;
    return new ApiError(body.error, body.message);
  } catch {
    return new ApiError("unexpected_error", `The server returned an unexpected response (${response.status}).`);
  }
}

export function fetchPrompts(): Promise<Prompt[]> {
  return request<Prompt[]>("/prompts");
}

export interface AssessOptions {
  /** Ask the server to score the recording with the traditional-feature baseline as well. */
  compare?: "baseline";
}

export function assess(recording: Blob, promptId: string, options: AssessOptions = {}): Promise<Assessment> {
  const form = new FormData();
  form.append("audio", recording, `recording.${extensionFor(recording.type)}`);
  form.append("prompt_id", promptId);
  const query = options.compare ? `?compare=${options.compare}` : "";
  return request<Assessment>(`/assess${query}`, { method: "POST", body: form });
}

// The server decodes by content, so the extension only helps humans reading logs.
function extensionFor(mimeType: string): string {
  if (mimeType.includes("wav")) return "wav";
  if (mimeType.includes("mpeg")) return "mp3";
  if (mimeType.includes("mp4") || mimeType.includes("m4a")) return "mp4";
  if (mimeType.includes("ogg")) return "ogg";
  return "webm";
}
