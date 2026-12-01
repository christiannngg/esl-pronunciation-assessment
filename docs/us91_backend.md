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
| `POST /assess` | multipart: `audio` (any browser format) + `prompt_id`. Returns sentence, word and phone feedback, warnings, timings. Optional query `?compare=baseline` (US 11.7, below) |

Errors always return `{error, message}`:

| Status | `error` | Cause |
|---|---|---|
| 400 | `compare_unavailable` | `?compare=` is not `baseline`, or the baseline bundle is not loaded on this server (US 11.7) |
| 404 | `unknown_prompt` | prompt id not in bank |
| 413 | `upload_too_large` | file above 8 MB |
| 422 | `invalid_audio` | empty, silent, too short (<0.8 s), too long (>20 s), not decodable |
| 422 | `alignment_failed` | recording does not match the sentence; no scores are returned |
| 500 | `scoring_failed`, `configuration_error` | server-side problem |

Warning `audio_clipped` is returned with a normal result.

Warning `poor_sentence_fit` (also with a normal result) means the alignment looks like the recording does not match the sentence: 21.73 % or more of the phones sit at the aligner's 30 ms minimum. It is a heuristic with a measured false-alarm rate (`docs/us92_no_participants.md`, section 3.4); the scores are still returned.

## Demo upgrades (US 11.7)

### Baseline side by side: `POST /assess?compare=baseline`

The response gets one more field, `baseline` (`null` unless asked for): `{label, sentence, words}`, the same shapes as the main result, for the **same recording and the same aligned words**. Nothing else in the response changes, and without the query parameter the baseline is never run.

B is the traditional-feature system of Sprints 3 and 8: scikit-learn models on MFCC statistics (156 values per segment), plus pitch, energy and pause features at sentence and word level (US 3.3 `pros`). Serving it needs two things the repository did not have, both added here:

1. **A saved fitted model.** Sprint 3 stored predictions, not models. `python -m src.models.baseline_serving_fit` refits B once on the SO762 training speakers and writes `results/models/baseline/b_serving.joblib` (git-ignored). Nothing is re-selected: family and hyper-parameter come from `results/tables/baseline/us31_selected.csv`.

   | Output | Model | Features |
   |---|---|---|
   | 4 sentence scores | random forest (leaf 3) | MFCC + pitch/energy/pause (181 columns) |
   | word accuracy | random forest (leaf 10) | MFCC + pitch/energy/pause (176) |
   | phone score | random forest (leaf 3); `--phone-score ridge` gives a much smaller file | MFCC (281) |
   | phone flag | logistic regression, balanced class weights, flagged above 0.5 | MFCC (281) |

   The headline B of the US 3.3 table used validation-tuned "+thr" decision weights for the phone flag. The demo uses the plain `cw` model with a 0.5 cut, so the flag column in the demo is not the headline number. The word and sentence models are the headline ones.
2. **The same features at serving time.** `src/serving/baseline_features.py` rebuilds every column from the recording and the aligned words (librosa MFCC and pYIN, the same functions as the training tables). `tests/test_baseline_parity.py` compares the result with the stored training tables for real utterances; it skips where the data are absent, so **run it on the Mac**. The scorer refuses a bundle whose column counts differ from what it builds (`ScoringError`), instead of misreading it.

The baseline adds the librosa feature extraction (pYIN is the slow part) to the request. Measure it with `src/serving/time_us117.py`; the number goes in the table below once measured.

### "Heard as" (informational only)

`ESL_HEARD=1` loads the US 11.4 recognizer (`facebook/wav2vec2-lv-60-espeak-cv-ft`, about 1.2 GB on first download) and adds two optional fields to every phone: `heard_outcome` (`match`, `substitution`, `deletion`) and `heard` (the ARPAbet sound, for a substitution only; absent when the recognizer's token has no ARPAbet equivalent). It **never changes a score, probability or flag** (tested). The flag threshold stays 0.075 from MT-GN15; US 11.4's fusion was adopted by its rule but is not served, because serving it would let the recognizer move the flag, which is a different feature from "heard as". The recognizer is a model trained on native speech and mishears some learners; the app words it as "may have sounded like", never as a fact. Off by default so the default request is not slowed.

Settings: `ESL_BASELINE=<path>` (default `results/models/baseline/b_serving.joblib`, loaded when the file exists), `ESL_HEARD=1`.

### Composite (US 11.5): not served

The composite (`ctxgop_wp` word/phone heads on top of MT-GN15's sentence heads) needs a second WavLM encoder, the context head's inference path and the recognizer's GOP for every phone at inference. None of that is built in the serving code, and the checkpoints are on the lab. The decision is made on the measurement of the table below; if it is "not served" the composite stays an offline result (reported with its test numbers in the model card) and the demo shows MT-GN15.

### Timing (CPU, one request's scoring step, validation clips with stored alignments)

Measured on the Mac (CPU, 1 thread, 8 validation clips of 3.0 s on average, stored alignments, one component per process; `src/serving/time_us117.py --only <component>`):

| Component | Median s per clip | Max s | Peak memory |
|---|---|---|---|
| Traditional features (B: librosa features + forests) | 0.138 | 0.146 | about 670 MB |
| Pretrained model (MT-GN15, seed 0) | 0.087 | 0.100 | about 1.4 GB |
| Phoneme recognizer (lv60) | 0.166 | 0.218 | about 530 MB (approximate) |

The first version of the script printed memory in the wrong unit for two components; the figures above are the corrected ones. Alignment with MFA, about 4 s per request, dominates the request time; none of the three adds a second. A composite would cost roughly one more encoder (+0.1 s, +1.4 GB) plus the recognizer.

**Serving decision (Tue Dec 1, Chris):** the composite is **not served**. Cost is not the reason (it would be acceptable); the serving path (checkpoint from the lab, context-head inference, recognizer GOP per phone at inference, parity check) is about a day of work that the freeze and the video need more. The composite stays an offline result with its test numbers in the model card. The demo serves MT-GN15, the B comparison and the "heard as" display.

## Design

- `AssessmentService` receives an `Aligner` and a `Scorer` (Protocols). Tests use fakes, so they need no torch or MFA.
- Requests run one at a time (a lock around align + predict). Latency is about 4 s, mostly MFA.
- Privacy: audio lives only in memory and in a temp folder that is deleted after each request. Nothing is logged or stored.
- Word and phone feedback is approximate (about 1 in 30 recordings aligns badly). The frontend must say so.

## Gate G2

- [ ] `pytest tests/test_serving_*.py` passes on the Mac
- [ ] `./run_backend.sh` starts and `/health` answers
- [ ] a real recording of a prompt returns feedback through `/docs`
