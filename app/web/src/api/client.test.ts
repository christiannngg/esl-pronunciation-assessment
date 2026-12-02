import { afterEach, describe, expect, it, vi } from "vitest";
import { SAMPLE_ASSESSMENT } from "../test/fixtures";
import { describeError } from "../copy/errors";
import { ApiError, SERVER_UNREACHABLE, assess, fetchClipAudio, fetchDemoClips } from "./client";

const recording = new Blob(["audio"], { type: "audio/webm" });

function respondWith(body: unknown, status = 200) {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status })));
}

afterEach(() => vi.unstubAllGlobals());

describe("assess", () => {
  it("posts the recording and prompt id as multipart form data", async () => {
    respondWith(SAMPLE_ASSESSMENT);

    await assess(recording, "p01");

    const [url, init] = vi.mocked(fetch).mock.calls[0];
    const form = (init as RequestInit).body as FormData;
    expect(String(url)).toMatch(/\/assess$/);
    expect(form.get("prompt_id")).toBe("p01");
    expect((form.get("audio") as File).name).toBe("recording.webm");
  });

  it("returns the parsed assessment", async () => {
    respondWith(SAMPLE_ASSESSMENT);
    await expect(assess(recording, "p01")).resolves.toEqual(SAMPLE_ASSESSMENT);
  });

  it("turns an error body into an ApiError with its code", async () => {
    respondWith({ error: "alignment_failed", message: "No match." }, 422);
    await expect(assess(recording, "p01")).rejects.toMatchObject({ code: "alignment_failed", message: "No match." });
  });

  it("reports an unreachable server", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const error = await assess(recording, "p01").catch((e: ApiError) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe(SERVER_UNREACHABLE);
  });

  it("copes with a non-JSON error response", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("oops", { status: 500 })));
    await expect(assess(recording, "p01")).rejects.toMatchObject({ code: "unexpected_error" });
  });

  it("asks for the baseline comparison only when told to", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => new Response(JSON.stringify(SAMPLE_ASSESSMENT), { status: 200 })));
    await assess(recording, "p01");
    await assess(recording, "p01", { compare: "baseline" });
    expect(String(vi.mocked(fetch).mock.calls[0][0])).toMatch(/\/assess$/);
    expect(String(vi.mocked(fetch).mock.calls[1][0])).toMatch(/\/assess\?compare=baseline$/);
  });

  it("explains when the server has no baseline loaded", async () => {
    respondWith({ error: "compare_unavailable", message: "not loaded" }, 400);
    const error = await assess(recording, "p01", { compare: "baseline" }).catch((e: ApiError) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(describeError(error as ApiError).title).toMatch(/comparison isn't available/);
  });
});

describe("demo clips", () => {
  it("returns the clips when the server is in demo mode", async () => {
    const clips = [{ prompt_id: "h01", utt_id: "1", kind: "held-out", split: "test", age_group: "adult", expert: {}, expert_words: [] }];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(clips), { status: 200 })));
    expect(await fetchDemoClips()).toEqual(clips);
  });

  it("returns null when demo mode is off or the answer is not a clip list", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "Not Found" }), { status: 404 })));
    expect(await fetchDemoClips()).toBeNull();
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify([{ id: "p01", text: "x" }]), { status: 200 })));
    expect(await fetchDemoClips()).toBeNull();
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    expect(await fetchDemoClips()).toBeNull();
  });

  it("downloads a clip's audio and reports a missing file", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("RIFF", { headers: { "content-type": "audio/wav" } })));
    expect((await fetchClipAudio("h01")).type).toBe("audio/wav");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: "clip_audio_missing", message: "m" }), { status: 404 })));
    await expect(fetchClipAudio("h01")).rejects.toMatchObject({ code: "clip_audio_missing" });
  });
});
