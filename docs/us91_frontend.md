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

## Not yet done (iteration 4)

- Band thresholds (8 and 5) are first guesses, not calibrated.
- Wording and the scale display get the clarity pass before the v0.9 freeze.

## Gate G3

- [ ] On the Mac in Chrome: record a prompt, get feedback, click a word
- [x] `npm test` and `npm run test:e2e` pass (checked in the build environment)
