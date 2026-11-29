import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useRecorder } from "./useRecorder";

/** A MediaRecorder that delivers the chunks it is given when stopped. */
function installFakeMediaRecorder(chunks: Blob[]) {
  class FakeMediaRecorder {
    static isTypeSupported = () => true;
    mimeType = "audio/webm";
    state: "inactive" | "recording" = "inactive";
    ondataavailable: ((event: { data: Blob }) => void) | null = null;
    onstop: (() => void) | null = null;
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      chunks.forEach((data) => this.ondataavailable?.({ data }));
      this.onstop?.();
    }
  }
  vi.stubGlobal("MediaRecorder", FakeMediaRecorder);
  const track = { stop: vi.fn() };
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [track] }) } });
  vi.stubGlobal("URL", { createObjectURL: () => "blob:fake", revokeObjectURL: vi.fn() });
  return track;
}

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function recordOnce() {
  const hook = renderHook(() => useRecorder());
  await act(() => hook.result.current.start());
  act(() => hook.result.current.stop());
  return hook;
}

describe("useRecorder", () => {
  it("returns the recording and releases the microphone", async () => {
    const track = installFakeMediaRecorder([new Blob(["abc"])]);
    const { result } = await recordOnce();
    expect(result.current.status).toBe("ready");
    expect(result.current.recording?.blob.size).toBe(3);
    expect(track.stop).toHaveBeenCalled();
  });

  it("reports when no audio was captured instead of offering an empty recording", async () => {
    installFakeMediaRecorder([new Blob([])]);
    const { result } = await recordOnce();
    expect(result.current.status).toBe("empty");
    expect(result.current.recording).toBeNull();
  });

  it("reports a blocked microphone", async () => {
    installFakeMediaRecorder([]);
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn().mockRejectedValue(new Error("denied")) } });
    const hook = renderHook(() => useRecorder());
    await act(() => hook.result.current.start());
    expect(hook.result.current.status).toBe("denied");
  });
});

describe("loadFile", () => {
  it("makes a chosen file the recording", () => {
    installFakeMediaRecorder([]);
    const hook = renderHook(() => useRecorder());
    const file = new File([new Uint8Array([1, 2, 3])], "clip.wav", { type: "audio/wav" });
    act(() => hook.result.current.loadFile(file));
    expect(hook.result.current.status).toBe("ready");
    expect(hook.result.current.recording?.blob).toBe(file);
  });

  it("rejects an empty file", () => {
    installFakeMediaRecorder([]);
    const hook = renderHook(() => useRecorder());
    act(() => hook.result.current.loadFile(new File([], "empty.wav", { type: "audio/wav" })));
    expect(hook.result.current.status).toBe("empty");
    expect(hook.result.current.recording).toBeNull();
  });
});
