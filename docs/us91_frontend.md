# US 9.1 — Frontend (iteration 3)

React + TypeScript + Vite app in `app/web/`. It records the learner, sends the clip to the backend and shows sentence, word and sound feedback.

## Run

    # terminal 1: backend
    ./run_backend.sh

    # terminal 2: frontend
    cd app/web
    npm install
    npm run dev          # http://127.0.0.1:5173

The backend only allows the origin `http://127.0.0.1:5173` / `http://localhost:5173`, so keep the port fixed. Use `VITE_API_URL` to point at a different backend.

## Test

    cd app/web
    npm test                         # unit and component tests (Vitest)
    npx playwright install chromium  # first time only
    npm run test:e2e                 # browser smoke test with a fake microphone

The smoke test plays a generated tone through Chrome's fake microphone, records it, checks that a multipart upload reaches `/assess`, and checks the results screen. The backend is mocked, so the test does not need the model. It does not prove the speech scores are right.

## Structure

| Path | Role |
|---|---|
| `src/api/` | Types mirroring `src/serving/schemas.py`, and the fetch client. Errors become `ApiError(code, message)`. |
| `src/hooks/` | `useRecorder` (microphone and MediaRecorder), `useAssessment` (upload state), `usePrompts`. |
| `src/components/` | One component per screen area. `Results` composes `SentenceScores`, `WordTimeline`, `WordDetail`. |
| `src/scoring/bands.ts` | The only place that turns a score into a band (clear, mostly clear, needs practice). |
| `src/copy/errors.ts` | User-facing text for every API error code and warning. |

## Behaviour

- Word blocks are as wide as the word took to say, coloured by band, and each carries a text label so colour is never the only cue.
- Phones flagged by the model say "might need practice", not "mispronounced".
- A fixed note says scores are estimates and that word and sound feedback is less reliable.
- **Upload a recording** lets you choose an audio file (for example a held-out `.wav`) instead of recording. It becomes the current recording and goes through the same **Get feedback** path as a microphone clip. Pick the file's own sentence; a different sentence is not rejected, but usually gets the `poor_sentence_fit` notice (see `docs/us92_no_participants.md`, section 3.4).
- Recording stops by itself at 18 s (the server limit is 20 s).

## Demo upgrades (US 11.7)

- **Compare with traditional features** (checkbox under the recorder). When ticked, the request is `POST /assess?compare=baseline` and the results get a table, "Two ways of scoring this recording": the four sentence scores and every word's band and score, with the traditional-feature model on the left and the pretrained model on the right, plus how many sounds each flags (the pretrained model's count follows the sensitivity slider). The server answers `compare_unavailable` when the baseline bundle is not loaded; the app then says so and tells the learner to untick the box.
- **Heard as.** When the server runs the recognizer, a sound the recognizer heard differently says "may have sounded like X" (or "a different sound" when it cannot name one) or "may have been left out" under the sound's score. It is shown whether or not the sound is flagged, never changes a flag, and nothing is shown for a sound heard as expected or when the recognizer is off.
- **Sensitivity slider**: done in US 11.2 (not repeated here).
- Alignment and wrong-sentence warnings from US 11.4 D–E were not adopted by their rules, so there are none.
- Tests: `Results.test.tsx` (comparison table, counts moving with the slider, heard-as wording, nothing for a match), `client.test.ts` (query string, `compare_unavailable` copy), two new Playwright smoke tests (toggle on and off).

## Final-video demo additions (Sprint 11.10)

Start the backend in demo mode to get them all: `DATA_ROOT=<dataset folder> ESL_DEMO=1 ./run_backend.sh` (add `ESL_HEARD=1` for the "heard as" note). Without `ESL_DEMO=1` the app is unchanged apart from the waveform and the rule switch.

- **Waveform with click-to-play words** (`Waveform.tsx`). The scored recording is drawn with each word's span in its band colour; selecting a word under the waveform plays just that word (50 ms either side) with a moving playhead. Shown for live recordings and replayed clips; it is silently left out when the browser cannot decode the clip.
- **Feedback rule switch** (in `Results.tsx`). "Tuned on validation speakers (Sprint 11)" uses the server's rule; "Original defaults (Sprint 9)" re-bands the same result client-side with the v1 rule (flag above 0.5, bands at 5 and 8) and moves the slider to 0.5. Nothing is re-scored. A summary line counts words that need practice and flagged sounds under the active rule, so the before/after is visible on one recording. Hidden when the server itself runs `ESL_DECISION=v1`.
- **Held-out replay tab** (`ReplayDashboard.tsx`, `ReplayScatter.tsx`, demo mode only). "Run all 12" fetches each of the 12 US 9.2 replay clips from the backend (`GET /demo/clips/{id}/audio`), scores it through the normal `POST /assess?compare=baseline` path (model only if the baseline is not loaded) and adds it to a scatter of experts' overall score against predicted overall score, with the baseline as open diamonds joined to the model's point. The panel keeps a running mean absolute error and Pearson correlation against the experts for both, and counts the clips where the model is closer. It says that 12 clips are descriptive, not a test set. "Failure example (x01)" runs the training-split alignment-failure clip on its own; it is never plotted. "Open" shows a clip's full feedback with the experts' sentence, word and sound scores beside the model's (`ExpertComparison.tsx`, `WordTimeline`, `WordDetail`).
- **Backend** (`src/serving/demo.py`, `ESL_DEMO=1`): the prompt bank gains the replay sentences (a replay token whose phones clash with the app bank, `the__0` in h04, gets its own variant), the MFA dictionary file is named after its content (the US 9.2 caching bug), `GET /demo/clips` lists the clips with the experts' scores read from the committed `results/tables/serving/heldout_replay*.csv` tables, and `GET /demo/clips/{id}/audio` serves the WAV from `$DATA_ROOT/processed/audio/so762` (never in the zip). Off by default.
- Tests: `Waveform.test.tsx`, `ReplayDashboard.test.tsx`, `agreement.test.ts`, three new cases in `Results.test.tsx`, demo-clip cases in `client.test.ts`; `tests/test_serving_demo.py` (10 tests). Vitest 61 passed, `tsc --noEmit` clean and the 4 Playwright smoke tests pass (checked in the build environment); `test_serving_api`, `test_serving_settings`, `test_serving_prompts` and `test_serving_demo` pass (34). Not checked on the Mac: run `npm test`, `npx tsc --noEmit`, `npm run test:e2e` and `pytest -q`, then click through the replay tab with the real backend once before recording.

## Not yet done (iteration 4)

- Band thresholds (8 and 5) are first guesses, not calibrated.
- Wording and the scale display get the clarity pass before the v0.9 freeze.

## Gate G3

- [ ] On the Mac in Chrome: record a prompt, get feedback, click a word
- [x] `npm test` and `npm run test:e2e` pass (checked in the build environment)
