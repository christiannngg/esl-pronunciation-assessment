import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { fireEvent } from "@testing-library/react";
import { SAMPLE_ASSESSMENT, SAMPLE_BASELINE } from "../test/fixtures";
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

  it("shows no comparison unless the server sent one", () => {
    render(<Results result={SAMPLE_ASSESSMENT} />);
    expect(screen.queryByRole("region", { name: /Comparison of two scoring methods/ })).not.toBeInTheDocument();
  });

  it("puts the two methods side by side with the same words", () => {
    render(<Results result={{ ...SAMPLE_ASSESSMENT, baseline: SAMPLE_BASELINE }} />);
    const table = screen.getByRole("region", { name: /Comparison of two scoring methods/ });
    expect(within(table).getByRole("columnheader", { name: "Traditional features" })).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: "Pretrained model" })).toBeInTheDocument();
    const overall = within(table).getByRole("row", { name: /Overall/ });
    expect(overall).toHaveTextContent("6.0 / 10");
    expect(overall).toHaveTextContent("8.2 / 10");
    expect(within(table).getByRole("row", { name: /world/ })).toHaveTextContent(/mostly clear \(6\.2\).*needs practice \(4\.1\)/);
  });

  it("bands the baseline with the plain cut-offs, not the ones tuned for the pretrained model", () => {
    const strict = { rule: "s11", phone_threshold: 0.075, practice_below: 9.6, clear_from: 9.65 };
    render(<Results result={{ ...SAMPLE_ASSESSMENT, decision: strict, baseline: SAMPLE_BASELINE }} />);
    const table = screen.getByRole("region", { name: /Comparison of two scoring methods/ });
    expect(within(table).getByRole("row", { name: /she/ })).toHaveTextContent(/mostly clear \(7\.4\)/);
  });

  it("counts the flagged sounds of each method, the model's by the chosen sensitivity", () => {
    render(<Results result={{ ...SAMPLE_ASSESSMENT, baseline: SAMPLE_BASELINE }} />);
    const row = screen.getByRole("row", { name: /Sounds that might need practice/ });
    expect(row).toHaveTextContent(/0.*1/);
    fireEvent.change(screen.getByRole("slider", { name: "Sound sensitivity" }), { target: { value: "0.05" } });
    expect(row).toHaveTextContent(/0.*2/);
  });

  it("words what the recognizer heard as a possibility, never a fact", async () => {
    const world = SAMPLE_ASSESSMENT.words[1];
    const heard = {
      ...SAMPLE_ASSESSMENT,
      words: [
        SAMPLE_ASSESSMENT.words[0],
        { ...world, phones: [{ ...world.phones[0], heard_outcome: "substitution" as const, heard: "V" }, { ...world.phones[1], heard_outcome: "deletion" as const }] },
      ],
    };
    render(<Results result={heard} />);
    await userEvent.click(screen.getByRole("button", { name: /world/ }));
    expect(screen.getByText("may have sounded like V")).toBeInTheDocument();
    expect(screen.getByText("may have been left out")).toBeInTheDocument();
  });

  it("says nothing about what was heard for a match or when the server did not run the recognizer", async () => {
    const world = SAMPLE_ASSESSMENT.words[1];
    const matched = { ...SAMPLE_ASSESSMENT, words: [SAMPLE_ASSESSMENT.words[0], { ...world, phones: world.phones.map((p) => ({ ...p, heard_outcome: "match" as const })) }] };
    const { rerender } = render(<Results result={matched} />);
    await userEvent.click(screen.getByRole("button", { name: /world/ }));
    expect(screen.queryByText(/may have/)).not.toBeInTheDocument();
    rerender(<Results result={SAMPLE_ASSESSMENT} />);
    expect(screen.queryByText(/may have/)).not.toBeInTheDocument();
  });

  it("uses a generic wording when the recognizer could not name the sound", async () => {
    const world = SAMPLE_ASSESSMENT.words[1];
    const result = { ...SAMPLE_ASSESSMENT, words: [SAMPLE_ASSESSMENT.words[0], { ...world, phones: [{ ...world.phones[0], heard_outcome: "substitution" as const, heard: null }, world.phones[1]] }] };
    render(<Results result={result} />);
    await userEvent.click(screen.getByRole("button", { name: /world/ }));
    expect(screen.getByText("may have sounded like a different sound")).toBeInTheDocument();
  });

  it("can go low enough to flag a sound the model thinks is very probably fine", () => {
    const quiet = { ...SAMPLE_ASSESSMENT, words: SAMPLE_ASSESSMENT.words.map((w) => ({ ...w, phones: w.phones.map((p) => ({ ...p, mispronunciation_probability: 0.004, flagged: false })) })) };
    render(<Results result={quiet} />);
    const slider = screen.getByRole("slider", { name: "Sound sensitivity" });
    expect(Number(slider.getAttribute("min"))).toBeLessThanOrEqual(0.001);
    expect(screen.getByTestId("sensitivity-readout")).toHaveTextContent(/0 flagged.*highest value in this recording is 0\.004/);
    fireEvent.change(slider, { target: { value: "0.003" } });
    expect(screen.getByTestId("sensitivity-readout")).toHaveTextContent(/4 flagged/);
  });

  it("keeps the chosen sensitivity when the parent holds it (a new recording does not reset it)", () => {
    const { rerender } = render(<Results result={SAMPLE_ASSESSMENT} sensitivity={0.02} />);
    expect(screen.getByRole("slider", { name: "Sound sensitivity" })).toHaveValue("0.02");
    rerender(<Results result={{ ...SAMPLE_ASSESSMENT }} sensitivity={0.02} />);
    expect(screen.getByRole("slider", { name: "Sound sensitivity" })).toHaveValue("0.02");
  });
});

describe("Results: demo additions", () => {
  const withRule = { ...SAMPLE_ASSESSMENT, decision: { rule: "s11", phone_threshold: 0.075, practice_below: 9.6, clear_from: 9.65 } };

  it("switches between the tuned and the original feedback rule", async () => {
    render(<Results result={withRule} />);
    // tuned: she 9.9 is clear (>= 9.65), world 4.1 needs practice; both of world's sounds are above 0.075
    expect(screen.getByTestId("feedback-summary")).toHaveTextContent("1 of 2 words need practice · 2 sounds might need practice");

    await userEvent.click(screen.getByLabelText("Original defaults (Sprint 9)"));

    // original: flag above 0.5 and bands at 5 and 8
    expect(screen.getByTestId("feedback-summary")).toHaveTextContent("1 of 2 words need practice · 1 sounds might need practice");
    expect(screen.getByTestId("sensitivity-readout")).toHaveTextContent("above 0.500");

    await userEvent.click(screen.getByLabelText("Tuned on validation speakers (Sprint 11)"));
    expect(screen.getByTestId("sensitivity-readout")).toHaveTextContent("above 0.075");
  });

  it("offers no rule switch when the server already uses the original rule", () => {
    render(<Results result={{ ...withRule, decision: { ...withRule.decision, rule: "v1", phone_threshold: 0.5, practice_below: 5, clear_from: 8 } }} />);
    expect(screen.queryByRole("group", { name: "Feedback rule" })).not.toBeInTheDocument();
  });

  it("shows the experts' word and sound scores for a replayed clip", async () => {
    const expert = {
      prompt_id: "h12",
      utt_id: "096470023",
      kind: "held-out" as const,
      split: "test",
      age_group: "adult",
      expert: { accuracy: 3, fluency: 3, prosodic: 3, total: 3 },
      expert_words: [
        { text: "she", accuracy: 10, phones: [2, 2] },
        { text: "world", accuracy: 3, phones: [0.4, 1.8] },
      ],
    };
    render(<Results result={withRule} expert={expert} />);
    expect(screen.getByText(/Held-out test speaker \(adult\), never seen in training/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /world needs practice model 4.1 · experts 3/ })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /world needs practice/ }));

    expect(screen.getByText("experts 0.4 / 2")).toHaveAttribute("data-low", "true");
  });
});
