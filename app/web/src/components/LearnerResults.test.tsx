import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { SAMPLE_ASSESSMENT } from "../test/fixtures";
import { LearnerResults } from "./LearnerResults";

describe("LearnerResults", () => {
  it("shows one whole-number score out of 10 with what it means", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    expect(screen.getByTestId("learner-overall")).toHaveTextContent("8");
    expect(screen.getByTestId("learner-level")).toHaveTextContent(/clear/i);
  });

  it("says the overall score is not an average of the three below", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    expect(screen.getByTestId("overall-note")).toHaveTextContent(/not an average/);
  });

  it("explains sounds, smoothness and melody in plain words", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    for (const key of ["accuracy", "fluency", "prosodic"]) expect(screen.getByTestId(`skill-${key}`)).toBeInTheDocument();
    expect(screen.getByText(/Do you speak without long stops/)).toBeInTheDocument();
  });

  it("tells the learner which word and sound to practice first", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    const list = screen.getByRole("region", { name: "Practice these first" });
    expect(within(list).getByText("world")).toBeInTheDocument();
    expect(within(list).getByText(/Practice the/, { selector: "span" })).toBeInTheDocument();
  });

  it("always shows the scoring legend", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    expect(screen.getByRole("region", { name: "How to read your results" })).toBeInTheDocument();
  });

  it("shows each sound of a tapped word as good or to practice", async () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    await userEvent.click(within(screen.getByRole("region", { name: "Practice these first" })).getByRole("button", { name: /world/ }));
    const sounds = screen.getByRole("region", { name: "Sounds in world" });
    expect(within(sounds).getByText("Practice this sound")).toBeInTheDocument();
    expect(within(sounds).getByText("Good")).toBeInTheDocument();
  });

  it("never calls a word clear when one of its sounds is flagged", () => {
    const words = SAMPLE_ASSESSMENT.words.map((word) => ({ ...word, accuracy: 10 }));
    render(<LearnerResults result={{ ...SAMPLE_ASSESSMENT, words }} />);
    const list = screen.getByRole("region", { name: "Practice these first" });
    expect(within(list).getByRole("button", { name: /world/ })).toHaveAttribute("data-band", "mostly");
  });

  it("explains a low-scoring word whose sounds are all good", async () => {
    const words = SAMPLE_ASSESSMENT.words.map((word) => ({ ...word, accuracy: 1, phones: word.phones.map((phone) => ({ ...phone, flagged: false })) }));
    render(<LearnerResults result={{ ...SAMPLE_ASSESSMENT, words }} />);
    const list = screen.getByRole("region", { name: "Practice these first" });
    await userEvent.click(within(list).getByRole("button", { name: /world/ }));
    const sounds = screen.getByRole("region", { name: "Sounds in world" });
    expect(within(sounds).getByText(/can’t tell which sound/)).toBeInTheDocument();
    expect(within(sounds).getAllByText("Not sure").length).toBeGreaterThan(0);
    expect(within(sounds).queryByText("Good")).not.toBeInTheDocument();
  });

  it("compares with the last try when there is one", () => {
    const before = { ...SAMPLE_ASSESSMENT, sentence: { ...SAMPLE_ASSESSMENT.sentence, total: 5.2 } };
    render(<LearnerResults result={SAMPLE_ASSESSMENT} previous={before} />);
    expect(screen.getByTestId("try-again")).toHaveTextContent(/Better: up 3/);
  });
});
