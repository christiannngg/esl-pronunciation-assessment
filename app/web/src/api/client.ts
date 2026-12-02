import type { ApiErrorBody, Assessment, DemoClip, Prompt } from "./types";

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

/**
 * The replay clips of demo mode, or null when the server is not in demo mode (ESL_DEMO=1 not set).
 * Anything other than a list of clips with expert scores also counts as "not in demo mode".
 */
export async function fetchDemoClips(): Promise<DemoClip[] | null> {
  try {
    const clips = await request<unknown>("/demo/clips");
    if (!Array.isArray(clips) || clips.length === 0) return null;
    const valid = clips.every((clip) => clip && typeof clip === "object" && "expert" in clip && "expert_words" in clip && "prompt_id" in clip);
    return valid ? (clips as DemoClip[]) : null;
  } catch {
    return null;
  }
}

/** The audio of one demo clip, as served by the backend from the dataset folder. */
export async function fetchClipAudio(promptId: string): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/demo/clips/${encodeURIComponent(promptId)}/audio`);
  } catch {
    throw new ApiError(SERVER_UNREACHABLE, `Cannot reach the practice server at ${API_URL}.`);
  }
  if (!response.ok) throw await toApiError(response);
  return new Blob([await response.arrayBuffer()], { type: response.headers.get("content-type") ?? "audio/wav" });
}
