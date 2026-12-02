import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { peaks } from "../audio/playable";
import { DEFAULT_CUTS } from "../scoring/bands";
import { SAMPLE_ASSESSMENT } from "../test/fixtures";
import { Waveform } from "./Waveform";

const decoded = { samples: new Float32Array(16000 * 3).map((_, i) => Math.sin(i / 20) * 0.5), sampleRate: 16000, durationS: 3 };

beforeAll(() => {
  vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:wave");
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  window.HTMLMediaElement.prototype.play = vi.fn().mockResolvedValue(undefined);
  window.HTMLMediaElement.prototype.pause = vi.fn();
});

describe("peaks", () => {
  it("scales the loudest slice to 1", () => {
    expect(peaks(new Float32Array([0, 0.5, -0.25, 0.1]), 2)).toEqual([1, 0.5]);
    expect(peaks(new Float32Array([]), 4)).toEqual([]);
  });
});

describe("Waveform", () => {
  it("marks each word and plays it when selected", async () => {
    const onSelect = vi.fn();
    render(
      <Waveform
        blob={new Blob(["x"])}
        words={SAMPLE_ASSESSMENT.words}
        cuts={DEFAULT_CUTS}
        selectedIndex={null}
        onSelect={onSelect}
        expertWords={[
          { text: "she", accuracy: 10, phones: [2, 2] },
          { text: "world", accuracy: 3, phones: [0.4, 1.8] },
        ]}
        decode={() => Promise.resolve(decoded)}
      />,
    );
    const word = await screen.findByRole("button", { name: "Play world (needs practice)" });
    expect(word).toHaveTextContent("exp. 3");
    await userEvent.click(word);
    expect(onSelect).toHaveBeenCalledWith(1);
    expect(window.HTMLMediaElement.prototype.play).toHaveBeenCalled();
  });

  it("draws nothing when the browser cannot decode the clip", async () => {
    const { container } = render(
      <Waveform
        blob={new Blob(["x"])}
        words={SAMPLE_ASSESSMENT.words}
        cuts={DEFAULT_CUTS}
        selectedIndex={null}
        onSelect={() => undefined}
        decode={() => Promise.reject(new Error("no"))}
      />,
    );
    await vi.waitFor(() => expect(container).toBeEmptyDOMElement());
  });
});
