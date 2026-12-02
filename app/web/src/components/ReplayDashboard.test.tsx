import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { DemoClip } from "../api/types";
import { SAMPLE_ASSESSMENT, SAMPLE_BASELINE } from "../test/fixtures";
import { ReplayDashboard } from "./ReplayDashboard";

function clip(id: string, total: number, kind: DemoClip["kind"] = "held-out"): DemoClip {
  return {
    prompt_id: id,
    utt_id: `utt-${id}`,
    kind,
    split: kind === "held-out" ? "test" : "train",
    age_group: "adult",
    expert: { accuracy: total, fluency: total, prosodic: total, total },
    expert_words: [
      { text: "she", accuracy: 10, phones: [2, 2] },
      { text: "world", accuracy: 3, phones: [0.4, 1.8] },
    ],
  };
}

const CLIPS = [clip("h01", 8), clip("h02", 9), clip("h03", 4), clip("x01", 4, "failure example")];

/** /demo/clips/<id>/audio returns a WAV; /assess returns the sample result with the given baseline. */
function serverScores(baseline: unknown = SAMPLE_BASELINE) {
  const fetchMock = vi.fn((url: string) => {
    if (url.includes("/audio")) return Promise.resolve(new Response("RIFF", { headers: { "content-type": "audio/wav" } }));
    return Promise.resolve(new Response(JSON.stringify({ ...SAMPLE_ASSESSMENT, baseline }), { status: 200 }));
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => vi.unstubAllGlobals());

describe("ReplayDashboard", () => {
  it("scores every held-out clip with the baseline and plots it against the experts", async () => {
    const fetchMock = serverScores();
    render(<ReplayDashboard clips={CLIPS} />);

    await userEvent.click(screen.getByRole("button", { name: "Run all 3" }));

    await vi.waitFor(() => expect(screen.getByTestId("replay-count")).toHaveTextContent("3 of 3"));
    const assessCalls = fetchMock.mock.calls.filter(([url]) => String(url).includes("/assess"));
    expect(assessCalls).toHaveLength(3);
    expect(assessCalls.every(([url]) => String(url).endsWith("?compare=baseline"))).toBe(true);
    // model total 8.2 against experts 8, 9, 4: |0.2| + |0.8| + |4.2| = 5.2 / 3
    expect(screen.getByTestId("replay-model-mae")).toHaveTextContent("1.73");
    // baseline total 6.0: 2 + 3 + 2 = 7 / 3
    expect(screen.getByTestId("replay-baseline-mae")).toHaveTextContent("2.33");
    expect(screen.getByTestId("replay-closer")).toHaveTextContent("2 of 3");
    expect(screen.getAllByRole("button", { name: /^h0\d: experts/ })).toHaveLength(3);
  });

  it("opens a scored clip with the experts' scores beside the model's", async () => {
    serverScores();
    render(<ReplayDashboard clips={CLIPS} />);
    await userEvent.click(screen.getByRole("button", { name: "Run all 3" }));
    await vi.waitFor(() => expect(screen.getByTestId("replay-count")).toHaveTextContent("3 of 3"));

    await userEvent.click(screen.getByRole("button", { name: /^h03: experts 4/ }));

    const table = screen.getByRole("region", { name: "Model and expert scores" });
    expect(within(table).getByRole("row", { name: /Overall 4 8.2 \(\+4.2\) 6.0 \(\+2.0\)/ })).toBeInTheDocument();
    expect(screen.getByTestId("feedback-summary")).toHaveTextContent("experts scored 1 word below 7");
  });

  it("runs the failure example on its own and labels it as training-split", async () => {
    serverScores(null);
    render(<ReplayDashboard clips={CLIPS} />);

    await userEvent.click(screen.getByRole("button", { name: "Failure example (x01)" }));

    expect(await screen.findByText(/Training-split clip, shown only as a failure example/, { selector: "p *, p" })).toBeInTheDocument();
    expect(screen.getByTestId("replay-count")).toHaveTextContent("0 of 3");
  });

  it("falls back to the model alone when the server has no baseline", async () => {
    const fetchMock = vi.fn((url: string) => {
      if (url.includes("/audio")) return Promise.resolve(new Response("RIFF", { headers: { "content-type": "audio/wav" } }));
      if (url.endsWith("?compare=baseline"))
        return Promise.resolve(new Response(JSON.stringify({ error: "compare_unavailable", message: "no" }), { status: 409 }));
      return Promise.resolve(new Response(JSON.stringify(SAMPLE_ASSESSMENT), { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<ReplayDashboard clips={CLIPS} />);

    await userEvent.click(screen.getByRole("button", { name: "Run all 3" }));

    await vi.waitFor(() => expect(screen.getByTestId("replay-count")).toHaveTextContent("3 of 3"));
    expect(screen.queryByTestId("replay-baseline-mae")).not.toBeInTheDocument();
  });

  it("shows a clip's error instead of a point", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(new Response(JSON.stringify({ error: "clip_audio_missing", message: "set DATA_ROOT" }), { status: 404 }))),
    );
    render(<ReplayDashboard clips={CLIPS} />);

    await userEvent.click(screen.getByRole("button", { name: "Run all 3" }));

    await vi.waitFor(() => expect(screen.getAllByText("clip_audio_missing")).toHaveLength(3));
    expect(screen.getByTestId("replay-count")).toHaveTextContent("0 of 3");
  });
});
