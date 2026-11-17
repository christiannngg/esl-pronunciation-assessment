import { afterEach, describe, expect, it, vi } from "vitest";
import { SAMPLE_ASSESSMENT } from "../test/fixtures";
import { ApiError, SERVER_UNREACHABLE, assess } from "./client";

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
});
