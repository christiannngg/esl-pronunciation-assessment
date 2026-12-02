import { expect, test, type Page } from "@playwright/test";
import { SAMPLE_ASSESSMENT, SAMPLE_BASELINE, SAMPLE_PROMPTS } from "../src/test/fixtures";

const API = "http://127.0.0.1:8000";
const CORS_HEADERS = { "access-control-allow-origin": "*" };

/** The real backend is not needed here: this checks the browser flow and what it uploads. */
async function mockBackend(page: Page, assessStatus: number, assessBody: unknown) {
  const uploads: { contentType: string; bytes: number; url: string }[] = [];

  await page.route(`${API}/prompts`, (route) =>
    route.fulfill({ json: SAMPLE_PROMPTS, headers: CORS_HEADERS }),
  );
  await page.route(/127\.0\.0\.1:8000\/assess(\?.*)?$/, async (route) => {
    const request = route.request();
    if (request.method() === "OPTIONS") {
      return route.fulfill({ status: 204, headers: { ...CORS_HEADERS, "access-control-allow-headers": "*" } });
    }
    uploads.push({ contentType: request.headers()["content-type"], bytes: request.postDataBuffer()?.length ?? 0, url: request.url() });
    return route.fulfill({ status: assessStatus, json: assessBody, headers: CORS_HEADERS });
  });
  return uploads;
}

async function recordAFewSeconds(page: Page) {
  await page.getByRole("button", { name: "Record", exact: true }).click();
  await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
  await page.waitForTimeout(2000);
  await page.getByRole("button", { name: "Stop" }).click();
}

test("record, upload and see feedback", async ({ page }) => {
  const uploads = await mockBackend(page, 200, SAMPLE_ASSESSMENT);
  await page.goto("/?view=dev");
  await expect(page.getByText("She is out of this world.", { exact: true }).first()).toBeVisible();

  await recordAFewSeconds(page);
  await page.getByRole("button", { name: "Get feedback" }).click();

  await expect(page.getByRole("heading", { name: "Your feedback" })).toBeVisible();
  await expect(page.getByRole("meter", { name: "Overall" })).toHaveAttribute("aria-valuenow", "8.2");
  await page.getByRole("button", { name: /^world needs practice/ }).click();
  await expect(page.getByRole("region", { name: "Sounds in world" })).toBeVisible();

  expect(uploads).toHaveLength(1);
  expect(uploads[0].contentType).toContain("multipart/form-data");
  expect(uploads[0].bytes).toBeGreaterThan(2000);
});

test("shows guidance when the recording does not match the sentence", async ({ page }) => {
  await mockBackend(page, 422, { error: "alignment_failed", message: "no match" });
  await page.goto("/?view=dev");

  await recordAFewSeconds(page);
  await page.getByRole("button", { name: "Get feedback" }).click();

  await expect(page.getByRole("alert")).toContainText("couldn't match your recording");
});


test("compare with traditional features: asks for it, shows both columns and what was heard", async ({ page }) => {
  const world = SAMPLE_ASSESSMENT.words[1];
  const withExtras = {
    ...SAMPLE_ASSESSMENT,
    baseline: SAMPLE_BASELINE,
    words: [
      SAMPLE_ASSESSMENT.words[0],
      { ...world, phones: [{ ...world.phones[0], heard_outcome: "substitution", heard: "V" }, world.phones[1]] },
    ],
  };
  const uploads = await mockBackend(page, 200, withExtras);
  await page.goto("/?view=dev");
  await expect(page.getByText("She is out of this world.", { exact: true }).first()).toBeVisible();

  await page.getByLabel("Compare with traditional features").check();
  await recordAFewSeconds(page);
  await page.getByRole("button", { name: "Get feedback" }).click();

  const comparison = page.getByRole("region", { name: "Comparison of two scoring methods" });
  await expect(comparison).toBeVisible();
  await expect(comparison.getByRole("columnheader", { name: "Traditional features" })).toBeVisible();
  await expect(comparison.getByRole("columnheader", { name: "Pretrained model" })).toBeVisible();
  expect(uploads).toHaveLength(1);
  expect(uploads[0].url).toContain("compare=baseline");

  await page.getByRole("button", { name: /^world needs practice/ }).click();
  await expect(page.getByText("may have sounded like V")).toBeVisible();
});

test("without the toggle the request has no comparison", async ({ page }) => {
  const uploads = await mockBackend(page, 200, SAMPLE_ASSESSMENT);
  await page.goto("/?view=dev");
  await recordAFewSeconds(page);
  await page.getByRole("button", { name: "Get feedback" }).click();
  await expect(page.getByRole("heading", { name: "Your feedback" })).toBeVisible();
  expect(uploads[0].url).not.toContain("compare");
  await expect(page.getByRole("region", { name: "Comparison of two scoring methods" })).toHaveCount(0);
});
