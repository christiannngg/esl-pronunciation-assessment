import { defineConfig } from "@playwright/test";
import { FAKE_MICROPHONE_CLIP } from "./e2e/fixtureClip";

export default defineConfig({
  testDir: "./e2e",
  globalSetup: "./e2e/globalSetup.ts",
  use: {
    baseURL: "http://127.0.0.1:4173",
    permissions: ["microphone"],
    launchOptions: {
      // Chrome plays this file instead of a real microphone.
      args: [
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        `--use-file-for-fake-audio-capture=${FAKE_MICROPHONE_CLIP}`,
      ],
    },
  },
  webServer: {
    command: "npm run build && npm run preview",
    url: "http://127.0.0.1:4173",
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
