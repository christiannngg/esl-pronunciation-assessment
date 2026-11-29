import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { fireEvent } from "@testing-library/react";
import { SAMPLE_ASSESSMENT } from "../test/fixtures";
import { Results } from "./Results";

describe("Results", () => {
  it("shows the four sentence scores on a 0 to 10 scale", () => {
    render(<Results result={SAMPLE_ASSESSMENT} />);
    expect(screen.getByRole("meter", { name: "Overall" })).toHaveAttribute("aria-valuenow", "8.2");
    expect(screen.getAllByRole("meter")).toHaveLength(4);
  });

  it("labels each word with a band, not only a color", () => {
    render(<Results result={SAMPLE_ASSESSMENT} />);
    expect(screen.getByRole("button", { name: /she clear/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /world needs practice/ })).toBeInTheDocument();
  });

  it("shows the sounds of a word when it is selected", async () => {
    render(<Results result={SAMPLE_ASSESSMENT} />);
    expect(screen.queryByText("might need practice")).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /world/ }));

    expect(screen.getByRole("region", { name: "Sounds in world" })).toBeInTheDocument();
    expect(screen.getByText("might need practice")).toBeInTheDocument();
  });

  it("explains an audio warning", () => {
    render(<Results result={{ ...SAMPLE_ASSESSMENT, warnings: ["audio_clipped"] }} />);
    expect(screen.getByRole("status")).toHaveTextContent(/very loud/);
  });

  it("always says the scores are estimates", () => {
    render(<Results result={SAMPLE_ASSESSMENT} />);
    expect(screen.getByText(/estimates to help you practise/)).toBeInTheDocument();
  });

  it("starts the sensitivity slider at the server's threshold", () => {
    const result = { ...SAMPLE_ASSESSMENT, decision: { rule: "s11", phone_threshold: 0.075, practice_below: 9.6, clear_from: 9.65 } };
    render(<Results result={result} />);
    expect(screen.getByRole("slider", { name: "Sound sensitivity" })).toHaveValue("0.075");
  });

  it("flags more sounds when the slider is moved left", async () => {
    render(<Results result={SAMPLE_ASSESSMENT} />);
    await userEvent.click(screen.getByRole("button", { name: /world/ }));
    expect(screen.getAllByText("might need practice")).toHaveLength(1);

    fireEvent.change(screen.getByRole("slider", { name: "Sound sensitivity" }), { target: { value: "0.05" } });

    expect(screen.getAllByText("might need practice")).toHaveLength(2);
  });

  it("uses the server's word bands", () => {
    const result = { ...SAMPLE_ASSESSMENT, decision: { rule: "s11", phone_threshold: 0.075, practice_below: 9.6, clear_from: 9.65 } };
    render(<Results result={result} />);
    expect(screen.getByRole("button", { name: /world needs practice/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /she clear/ })).toBeInTheDocument();
  });
});
