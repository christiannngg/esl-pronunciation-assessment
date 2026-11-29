# US 9.1 — Backend (iteration 2)

FastAPI service that scores one recording against one prompt from the fixed bank.
Model: MT-GN15, seed 0 (CPU). Alignment: live Montreal Forced Aligner.

## Run

    ./run_backend.sh                     # http://127.0.0.1:8000, docs at /docs
    pytest tests/test_serving_*.py       # unit + API tests (fakes), integration test runs if everything is installed

## API

| Route | Purpose |
|---|---|
| `GET /health` | `{status, model}` |
| `GET /prompts` | the 16 prompts: `{id, text}` |
| `POST /assess` | multipart: `audio` (any browser format) + `prompt_id`. Returns sentence, word and phone feedback, warnings, timings |

Errors always return `{error, message}`:

| Status | `error` | Cause |
|---|---|---|
| 404 | `unknown_prompt` | prompt id not in bank |
| 413 | `upload_too_large` | file above 8 MB |
| 422 | `invalid_audio` | empty, silent, too short (<0.8 s), too long (>20 s), not decodable |
| 422 | `alignment_failed` | recording does not match the sentence; no scores are returned |
| 500 | `scoring_failed`, `configuration_error` | server-side problem |

Warning `audio_clipped` is returned with a normal result.

Warning `poor_sentence_fit` (also with a normal result) means the alignment looks like the recording does not match the sentence: 21.73 % or more of the phones sit at the aligner's 30 ms minimum. It is a heuristic with a measured false-alarm rate (`docs/us92_no_participants.md`, section 3.4); the scores are still returned.

## Design

- `AssessmentService` receives an `Aligner` and a `Scorer` (Protocols). Tests use fakes, so they need no torch or MFA.
- Requests run one at a time (a lock around align + predict). Latency is about 4 s, mostly MFA.
- Privacy: audio lives only in memory and in a temp folder that is deleted after each request. Nothing is logged or stored.
- Word and phone feedback is approximate (about 1 in 30 recordings aligns badly). The frontend must say so.

## Gate G2

- [ ] `pytest tests/test_serving_*.py` passes on the Mac
- [ ] `./run_backend.sh` starts and `/health` answers
- [ ] a real recording of a prompt returns feedback through `/docs`
