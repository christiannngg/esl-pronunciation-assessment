import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { SAMPLE_PROMPTS } from "./test/fixtures";

function serverReturns(prompts: unknown, status = 200) {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(prompts), { status })));
}

afterEach(() => vi.unstubAllGlobals());

describe("App", () => {
  it("shows the first sentence once prompts load", async () => {
    serverReturns(SAMPLE_PROMPTS);
    render(<App />);
    expect(await screen.findByText("She is out of this world.", { selector: "p" })).toBeInTheDocument();
  });

  it("moves to the next sentence", async () => {
    serverReturns(SAMPLE_PROMPTS);
    render(<App />);
    await screen.findByText("She is out of this world.", { selector: "p" });

    await userEvent.click(screen.getByRole("button", { name: "Next sentence" }));

    expect(screen.getByText("Please call Stella.", { selector: "p" })).toBeInTheDocument();
  });

  it("hides developer controls in the default learner view and shows them in Dev", async () => {
    serverReturns(SAMPLE_PROMPTS);
    render(<App />);
    await screen.findByText("She is out of this world.", { selector: "p" });
    expect(screen.queryByLabelText("Compare with traditional features")).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Dev" }));

    expect(screen.getByLabelText("Compare with traditional features")).toBeInTheDocument();
  });

  it("tells the learner how to start the server when it is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/run_backend\.sh/);
  });
});
