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

  it("explains sounds, smoothness and melody in plain words", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    for (const key of ["accuracy", "fluency", "prosodic"]) expect(screen.getByTestId(`skill-${key}`)).toBeInTheDocument();
    expect(screen.getByText(/Do you speak without long stops/)).toBeInTheDocument();
  });

  it("tells the learner which word and sound to practise first", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    const list = screen.getByRole("region", { name: "Practise these first" });
    expect(within(list).getByText("world")).toBeInTheDocument();
    expect(within(list).getByText(/Practise the/, { selector: "span" })).toBeInTheDocument();
  });

  it("always shows the scoring legend", () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    expect(screen.getByRole("region", { name: "How to read your results" })).toBeInTheDocument();
  });

  it("shows each sound of a tapped word as good or to practise", async () => {
    render(<LearnerResults result={SAMPLE_ASSESSMENT} />);
    await userEvent.click(within(screen.getByRole("region", { name: "Practise these first" })).getByRole("button", { name: /world/ }));
    const sounds = screen.getByRole("region", { name: "Sounds in world" });
    expect(within(sounds).getByText("Practise this sound")).toBeInTheDocument();
    expect(within(sounds).getByText("Good")).toBeInTheDocument();
  });

  it("compares with the last try when there is one", () => {
    const before = { ...SAMPLE_ASSESSMENT, sentence: { ...SAMPLE_ASSESSMENT.sentence, total: 5.2 } };
    render(<LearnerResults result={SAMPLE_ASSESSMENT} previous={before} />);
    expect(screen.getByTestId("try-again")).toHaveTextContent(/Better: up 3/);
  });
});
