# Sprint 11 — Closing the Word/Phone Gap, Benchmarking, and the Final Video

**Status:** plan, written Sat 2026-11-28 before any Sprint 11 work. Context: `docs/sprint10_plan.md`, `docs/weakness_fix_casebook.md`, `docs/us92_no_participants.md`, the course submission rubric (100 points, video only, no written report).

**Deadline:** Wed Dec 9, 11:59 pm. Internal target: **posted by Tue Dec 8, 6 pm**. Lab account ends Dec 12. Peer reviews due Sat Dec 12.

## Why this sprint exists

Sprint 10 froze the results (`results-freeze-v1`) and the demo (`demo-v1.0`). A review of the repo against the submission rubric found three gaps that cost points on **technical approach (30)**, **qualitative story (20)** and **demo (15)**:

1. **No external benchmark.** Every comparison is against our own baseline. We keep the official SpeechOcean762 test split, so test PCCs are directly comparable to published systems. That comparison is not in the README or the slides yet.
2. **Word- and phone-level feedback is the weakest part, and the demo shows it.** 0 of 18 planted target phones were flagged. 2 of 13 expert-marked errors in the held-out replay were flagged. 9 expert-low words all scored ≥ 6.1.
3. **Three weaknesses are disclosed but not attacked:** low-score compression (casebook case 7, *open*), alignment failures that return normal-looking scores (case 8), and wrong-sentence recordings, where the current guard catches about 9 in 10.

### Facts this plan starts from (checked on 2026-11-28)

| fact | source | consequence |
| --- | --- | --- |
| MT-GN15 test PCC: sentence accuracy 0.729, fluency 0.788, prosody 0.778, total 0.739, word accuracy 0.462, phone score 0.563 | `results/tables/generalization/us81_slices.csv` | Parity with GOPT at sentence level (its values lie inside our 95% intervals), GOPT clearly ahead at word and phone level (US 11.1, result below) |
| Published GOPT (Librispeech acoustic model), mean ± SD over 5 seeds: sentence accuracy 0.714, fluency 0.753, prosody 0.760, total 0.742, word accuracy 0.533, phone PCC 0.612 (phone MSE 0.085) | Gong et al. 2022, Table 1; transcribed with the verbatim row into `results/tables/external/gopt_published.csv` on 2026-11-29 (two independent reads of the PDF agree) | **All values verified.** Their test set (2,500 utterances, 15,967 words, 47,369 phones) is exactly the set we score |
| Planted reads: target-phone mispronunciation probability is ≤ 0.0065 on all 18 planted reads | `results/tables/serving/planted_results.csv` | **Lowering the threshold cannot fix the planted case.** The model does not rank those phones as errors at all. Only a new signal (US 11.4) or a new head (US 11.5) can |
| Held-out replay: of 13 expert-marked errors, a threshold of 0.5 flags 2 (3 false alarms of 227 correct phones); 0.1 flags 4 (11 FA); 0.05 flags 7 (13 FA) | `results/tables/serving/heldout_replay_words.csv` | The operating point matters for real learner errors (US 11.2). n = 12 clips, so this is a motivation, **not** the selection evidence; selection is on validation |
| Each phone head scores one phone from its mean-pooled frames + a canonical-phone one-hot; no context across phones | `src/models/multitask.py` (`pool_units`, `make_head`) | The architectural difference from GOPT (a transformer over the phone sequence) is the main candidate explanation for the word/phone gap (US 11.5) |
| Word / phone prediction slopes 0.258 / 0.319 on test | `us81_slices.csv` | Fixed band cut-offs (8 and 5 in `bands.ts`) almost never reach "needs practice" (US 11.2, 11.3) |
| Serving checkpoints: `mt63_gradnorm_a15/so762/fold0_seed{0,1,2}.pt` exist locally | `results/models/multitask/` | Validation predictions can be regenerated on CPU, with no GPU needed for US 11.2 and 11.3 |
| The 36 planted reads were at `~/planted_reads/r01.wav … r36.wav` (outside the repo) | user, 2026-11-28 | Copied on 2026-11-29 to `data/external/planted_reads/` (git-ignored by `data/external/*`, never zipped). Checksums, durations and format (all 16 kHz mono 16-bit, 2.3 to 6.2 s) are in the **tracked** `results/tables/serving/planted_reads_manifest.csv`; a manifest inside `data/external/` would have been ignored too |
| Lab: two RTX 5090s under Slurm (max 1 GPU, 8 cores, 24 GB RAM, 2 days per job; 2 GPUs per person); on 2026-11-29 only `cbu-5090-right` was online | user, `cbu-lab-guide.md`; smoke job 486 | Measured: 37 s/epoch, about 10 min per seed; see the Compute log |

### Rules carried over from Sprints 3–10

- Every selection is made on **validation** (19 speakers) by a rule written in this file **before** the run. Test is touched **once per new system**.
- Uncertainty = 500-sample speaker-level paired bootstrap on the 125 test speakers. Each new comparison family is declared here and Holm-corrected.
- `results-freeze-v1` stays reproducible. New numbers enter `results/final/numbers.json` under new keys. `audit_numbers` must pass before the video is recorded.
- A fix that fails its rule is reported as a negative result, not dropped (the casebook pattern).
- The served model changes only if a new system passes its rule **and** the serving parity check.

### Priority and cut line

| priority | stories | if time runs out |
| --- | --- | --- |
| **Must** (no GPU) | 11.0, 11.1, 11.2, 11.3, 11.9, 11.10, 11.11 | none can be dropped |
| **Should** (inference only) | 11.4, 11.7 | 11.7 can shrink to the sensitivity slider only |
| **Could** (training) | 11.5, 11.6, 11.8 | **Hard stop Fri Dec 4, 6 pm.** Whatever has not reached its test evaluation by then is reported as "designed, not run" in the casebook and dropped from the video |

---

## Sprint 11.0 — Setup and Compute Budget (Sun Nov 29)

**US 11.0** — As the researcher, I want a measured compute budget and all inputs in place before any new work, so that the plan's GPU stories are scheduled on facts rather than guesses.
- Tasks:
  - Create branch `sprint11` from the `results-freeze-v1` / `demo-v1.0` commit. Keep `main` at the frozen state until US 11.9.
  - Copy `~/planted_reads/r01–r36.wav` to `data/external/planted_reads/`. Confirm `.gitignore` and `scripts/make_submission_zip.sh` exclude the folder, and record file sizes, format and sha256 in `results/tables/serving/planted_reads_manifest.csv` (tracked, no audio; `data/external/*` is git-ignored, so the manifest cannot live there).
  - On the lab: submit a 2-epoch MT-GN15 smoke job (`sbatch --gres=gpu:1`, same recipe as `scripts/lab/run_63_local.sh`). Log s/epoch, peak GPU memory, and whether two jobs fit on the card at once.
  - Compute the full-run estimate: epochs × s/epoch × seeds × variants. Write it into section "Compute log" at the bottom of this file.
  - Apply the scheduling rule (fixed now): if all US 11.5/11.6 variants × 3 seeds finish by **Thu Dec 3, 6 pm** across both GPUs, run them all. Otherwise screen every variant with **seed 0 only on validation**, then run seeds 1–2 for the single selected variant.
  - Run `pytest -q` on the branch and record the result as the Sprint 11 baseline.
- **Deliverable:** compute log with measured timings and the chosen schedule; planted reads in place; green test baseline.

**Status (Sun Nov 29, 2026).**
- Done: branch `sprint11` created; 36 planted reads copied and manifest written (above); partial test baseline recorded (Compute log).
- **Done (Sun Nov 29, job 486, `cbu-5090-right`, commit e2aa7b9):** the lab smoke job ran the real MT-GN15 recipe for 3 epochs, once alone and once as two jobs at the same time. Timings and the schedule are in the Compute log below.
- **Done (you):** the full-suite baseline in the Mac conda environment (`pytest -q`) passed. The cloud workspace has no `torch`, so 76 tests skip there and `test_baseline.py` cannot be collected.

---

## Sprint 11.1 — External Benchmark (Sun Nov 29)

**US 11.1** — As a reviewer, I want the model compared with published SpeechOcean762 results on the same official test split, so that I can judge whether the numbers are competitive and not just better than the project's own baseline.
- Tasks:
  - Re-read GOPT (Gong et al., ICASSP 2022, arXiv 2205.03432) Table 1. Transcribe the Librispeech-acoustic-model row (phone PCC, word accuracy PCC, utterance accuracy / fluency / prosody / total PCC) into `results/final/tables/t7_external.csv`, with the paper, table number and a `verified_on` date per value. No value is entered from memory.
  - Optionally add at most two more systems reported on the official test split (e.g. one self-supervised-encoder system), only if their paper's table is read directly. Add each to the citation list in the README.
  - Build the PCC ladder (B, F, FT-base, MT-GN15) on the same tasks from `us81_slices.csv`, or recompute from the `results/analysis/us71` bundles where a system is missing. Use the existing `metrics.py` PCC.
  - Write `report_final_extra` (or extend it) to produce figure **F8 external benchmark**: grouped bars, ours vs GOPT per task, our 95 % speaker-bootstrap interval shown, published values as points (no interval available).
  - Register every number in `numbers.json`; extend `audit_numbers` to check `t7_external.csv`.
  - Write the comparison caveats next to the table: our predictions are a 3-seed average while GOPT reports a mean over runs; GOPT is GOP-feature-based on an ASR acoustic model, ours is a fine-tuned self-supervised encoder; the test speakers and labels are the same.
- **Deliverable:** `t7_external.csv`, figure F8, README "Comparison with published results" section, and one slide.

**Status (Sun Nov 29, 2026): done, except the slide (US 11.10) and the optional extra published systems.** Files: `src/evaluation/report_external.py`, `tests/test_report_external.py` (12 tests), `results/tables/external/gopt_published.csv`, `results/final/tables/t7_external.csv` and `t7_external_compare.csv`, `results/final/figures/f8_external.{png,pdf}`, 132 new `numbers.json` entries (the 629 old ones are unchanged), `audit_external()` in `audit_numbers.py` (it catches a doctored value and a doctored verdict; the audit passes with 0 failures), and a README section. The `report_final` tables for earlier sprints regenerate byte-identically.

**Result, and a correction to the planning note.** The comparison rule (written in `report_external.py` before the table existed) gives:

| task | MT-GN15 PCC [95% interval] | GOPT | verdict |
| --- | --- | --- | --- |
| sentence accuracy | 0.729 [0.664, 0.773] | 0.714 | not distinguishable |
| sentence fluency | 0.788 [0.712, 0.845] | 0.753 | not distinguishable |
| sentence prosody | 0.778 [0.704, 0.836] | 0.760 | not distinguishable |
| sentence total | 0.739 [0.672, 0.792] | 0.742 | not distinguishable |
| word accuracy | 0.462 [0.390, 0.513] | 0.533 | **GOPT better** |
| phone score | 0.563 [0.510, 0.607] | 0.612 | **GOPT better** |
| phone score MSE | 0.093 [0.064, 0.122] | 0.085 | not distinguishable |

The earlier planning note said we are "above GOPT on sentence fluency and prosody". The point estimates are higher, but GOPT's value lies inside our interval, so the supportable claim is **parity at sentence level, GOPT ahead at word and phone level**. Two further facts for the talk: the MFCC baseline already reaches 0.747 PCC on sentence fluency (GOPT 0.753), so sentence scores are not where models differ most; and on phone score the gap is clear in correlation but not clearly in squared error. Both support US 11.5 (context-aware word and phone heads) as the first training story.

---

## Sprint 11.2 — Feedback Operating Points (Mon Nov 30)

**US 11.2** — As an ESL learner, I want the "might need practice" flags and word bands to fire on my real errors, so that the feedback points at sounds I actually got wrong instead of almost always saying "clear".
- Tasks:
  - Regenerate **validation** predictions (19 speakers, stored batch alignments) for MT-GN15 seeds 0–2 on CPU and save them as `results/analysis/s11/MT-GN15__<task>__val.npz` (same `y / pred / speaker` keys as the us71 bundles, plus `prob` for the mispronunciation head).
  - **Phone flag, rule fixed now:** choose the threshold on validation that maximises **F2** (recall-weighted, β = 2) of `phone_mispron_t1.0`, searched over a grid of 0.005–0.5. Rationale: in a practice tool a missed error costs more than a false "might need practice". Report precision, recall, F1, F2 and the false-alarm rate per 100 phones on test, against the current 0.5.
  - **Word band, rule fixed now:** define a low word as one with an expert word accuracy below 7. Choose the "needs practice" cut-off on predicted word accuracy that maximises F2 for detecting low words on validation, and the "clear" cut-off as the value above which ≥ 95 % of validation words are expert ≥ 8. Report on test.
  - Evaluate both on test once with a paired speaker bootstrap against the current rule (family **H4**, 2 comparisons, Holm).
  - Re-score the existing held-out replay CSVs (no new inference needed, probabilities are saved) and the planted reads at the new threshold. **Expected and to be stated:** the planted reads will still not be flagged (max probability 0.0065).
  - Write the new thresholds into `serving/stats.json` under a new key (`decision_s11`), keep the old one, and make the backend read the active rule from settings so the old behaviour stays reproducible.
  - Expose `mispron_prob` to the front end (already in the response) and add a **sensitivity slider** (default = the selected threshold; range 0.01–0.5) that re-flags phones on the client without re-running the model. Unit tests: slider re-flags correctly; default equals the stats value.
- **Deliverable:** `results/tables/s11/us112_operating_points.csv`, updated `stats.json`, slider in the app, a casebook update for case 1 (operating point), and a before/after row for the held-out replay.

**Rules made precise (Sun Nov 29, written before any US 11.2 number was computed; the choices below fill gaps in the bullets above and change none of them).**
- *Which predictions.* The served model is the **seed-0 checkpoint** (`src/serving/model.py`), so every threshold is selected on, and evaluated for, the seed-0 outputs (`results/analysis/s11/MT-GN15__<head>__{val,test}_seed0.npz`). The 3-seed average (`__val.npz`) is reported as a sensitivity row and never selects anything. (Validation probabilities of the two differ by up to 0.57 on single phones, so the choice matters.) The US 11.3 selection ran on the 3-seed average; see its status block.
- *Phone flag.* Positive = expert phone score below 1. Flag = probability above t, t on the grid 0.005 to 0.5 in steps of 0.005; the maximum F2 wins, ties go to the larger t. Current rule: t = 0.5.
- *Word band.* Low word = expert word accuracy below 7. "Needs practice" = predicted accuracy below c1, c1 on a 0.05 grid from 3 to 9.95; maximum validation F2, ties to the lower c1. "Clear" = predicted accuracy at or above c2, the smallest value on the same grid for which at least 95 % of the validation words predicted at or above it have expert accuracy of 8 or more, counting only values that leave at least 100 validation words in the clear band; if none exists, c2 stays 8. c2 must exceed c1. Current rule: c1 = 5, c2 = 8 (`bands.ts`). The 11.3 map is not applied (it was not adopted), so selection uses the served scores.
- *Test, once.* On the 125 test speakers: precision, recall, F1, F2, flagged share and false alarms per 100 phones (words: the same for the practice flag, plus the share of clear words that are expert 8 or more). Family **H4** = the paired 500-sample speaker bootstrap (seed 0) of F2(new) minus F2(current), for the phone flag and for the word practice flag; Holm over these 2. The clear-band check is reported, not tested.
- *Replay and planted reads.* The existing held-out replay CSV (12 clips, 13 expert-marked error phones, 9 expert-low words) and the 36 planted reads are re-scored at the new rule. Descriptive only; n is too small to select on.

**Status (Sun Nov 29, 2026): analysis, backend and front end written; casebook case 1 and figure still open.** Selection ran on validation with the rules above, on the served seed-0 checkpoint (the 3-seed average is not what the demo serves), and the test split was touched once (`s11_operating_points.py test` refuses a second run without `--force`). Files: `src/evaluation/s11_val_predictions.py`, `s11_operating_points.py`, `src/serving/decision.py`, `tests/test_s11_operating_points.py`, `tests/test_serving_decision.py`, `results/tables/s11/us112_*`.

| Level (test, 125 speakers) | Rule | Precision | Recall | F2 | False alarms / 100 |
| --- | --- | --- | --- | --- | --- |
| Phone flag | current, > 0.5 | 0.434 | 0.322 | 0.339 | 1.75 |
| Phone flag | selected, > 0.075 | 0.329 | 0.513 | 0.461 | 4.38 |
| Word "needs practice" | current, < 5 | 0.680 | 0.077 | 0.094 | 0.29 |
| Word "needs practice" | selected, < 9.6 | 0.284 | 0.675 | 0.529 | 13.8 |

- F2 gains: phone +0.122 (bootstrap CI 0.094 to 0.146), word +0.436 (0.384 to 0.480). H4, Holm: both significant; the bootstrap p is below 1/500 (the resolution of 500 resamples), so it is reported as "< 0.002", not 0.
- **What this does not fix.** Precision falls: the new phone rule is right on about 33 % of its flags, and flags 6.5 % of phones. Held-out replay (12 clips): the phone rule goes from 2 to 5 of 13 expert-marked errors, with 12 false alarms instead of 3; the word rule goes from 0 to 6 of 9, with 10 false alarms. The planted reads are **still not flagged**: the target-phone probability is at most 0.0065 on all 18 planted reads, and one normal read is flagged at 0.086. The operating point cannot help an error the model scores as correct.
- **Product decision (made Sun Nov 29: ship the selected word bands).** The word bands selected by the rule are degenerate: "needs practice" below 9.6 and "clear" from 9.65 leave a "mostly clear" band 0.05 wide, and 19 % of words are flagged with 28 % precision. The phone threshold and the slider are a clear gain for recall. The word bands are a trade-off, not a free improvement. Options: ship s11 bands as selected; or keep the v1 bands (5 and 8) and ship only the phone threshold and slider. The old behaviour is reproducible with `ESL_DECISION=v1`.
- Serving: `ESL_DECISION` (default `s11`) picks the rule; the response carries a `decision` object; `stats.json` holds `decision_s11` next to the old key. The front end reads thresholds from the response and falls back to the Sprint 9 values when it is absent. The slider (0.01 to 0.5, default = the server's threshold) re-flags sounds on the client and resets for each new assessment.
- Not run on this machine: the front-end tests and type check (the device has Mac `node_modules`). Run `cd app/web && npm test && npx tsc --noEmit` and the Playwright smoke test.

---

## Sprint 11.3 — Post-hoc De-compression of Low Scores (Mon Nov 30 – Tue Dec 1)

**US 11.3** — As the researcher, I want to test a calibration fix for low-score compression without retraining, so that casebook case 7 moves from "open" to a measured result.
- Tasks:
  - On the US 11.2 validation predictions, fit two candidate maps per head (`word_accuracy`, `phone_score`): (a) **isotonic regression** of truth on prediction; (b) **variance matching**: an affine map that sets the prediction mean and SD equal to the truth's on validation.
  - **Rule fixed now:** a map is adopted for a head if, on validation, it reduces the absolute bias in the lowest truth bin (word < 5, phone < 1) by at least 30 % **and** raises RMSE by no more than 5 % relative. If both maps qualify, pick the lower validation RMSE.
  - Evaluate the adopted map on test once: slope, lowest-bin bias, RMSE, PCC (unchanged by an affine map; say so) and recall of expert-low words at the US 11.2 band. Paired speaker bootstrap against the uncalibrated model; family **H5** (2 heads, Holm).
  - If adopted, apply it in `src/serving/model.py` behind a setting, add a parity test (calibrated serving output = offline calibrated bundle), and update `bands.ts` cut-offs only if US 11.2 selected them on calibrated scores. **Order matters:** run 11.3 selection first, then the 11.2 word-band selection on whichever scores will be served. Log the order in this file.
  - State the limitation explicitly: a monotone map changes the scale, not the ranking; it cannot make the model notice errors it ranks as correct.
- **Deliverable:** `results/tables/s11/us113_calibration.csv`, figure F9 (predicted vs expert for word accuracy, before/after, with the identity line), casebook case 7 rewritten with an outcome.

**Status (Sun Nov 29, 2026): negative result; no map adopted, test not touched.** Run first, as required, so US 11.2 selected on the unmodified served scores (order logged here). On validation, neither the isotonic nor the variance-matching map met the rule (30 % less absolute bias in the lowest bin with at most 5 % more RMSE) for `word_accuracy` or `phone_score`; `us113_calibration.csv` says "none" for both heads. Leave-one-speaker-out columns are in `us113_loso.csv`. Reading: the compression is regression to the mean for a rare class, which a map fitted on 19 validation speakers cannot undo without raising error elsewhere. Casebook case 7 stays "open", now with a measured attempt behind it. Files: `s11_calibration.py`, `tests/test_s11_calibration.py` (10 tests). Figure F9 (`f9_calibration_maps`) was made in US 11.9 as a negative-result figure: the two maps that were tried, against the identity line.

---

## Sprint 11.4 — Phoneme-Recognizer Channel (Mon Nov 30 – Thu Dec 3)

**US 11.4** — As an ESL learner, I want to see which sound I actually produced ("expected /ð/, heard /d/"), and as the researcher I want an independent check of what was said and where, so that the app can give substitution / deletion / insertion feedback and catch wrong-sentence and badly aligned recordings.
- Tasks:
  - **Model choice:** a pretrained CTC phoneme recognizer from the Hugging Face hub (candidates: `facebook/wav2vec2-lv-60-espeak-cv-ft`, `facebook/wav2vec2-xlsr-53-espeak-cv-ft`). Read each model card for licence and training data before use and record both in `docs/model_card.md`. Inference only; no training in this story.
  - Write `src/features/phone_recognizer.py`:
    - greedy CTC decoding to a phone string;
    - an **IPA → ARPAbet (39-phone) map** matching SpeechOcean762 / L2-ARCTIC phone sets, with unit tests over every canonical phone and a list of the IPA symbols that have no ARPAbet target (mapped to `<unk>`, counted);
    - Levenshtein alignment of recognized vs canonical phones → per canonical phone: `match / substitution(heard X) / deletion`, plus insertions between phones;
    - a **GOP-style score** per canonical phone: mean log-posterior of the canonical phone over its MFA frames from the CTC model's frame posteriors.
  - **Evaluation A: mispronunciation detection, SpeechOcean762 test** (all 47,369 phones). AUROC and macro-F1 of (i) recognizer mismatch, (ii) GOP score, (iii) MT-GN15 probability, (iv) a **late-fusion** logistic regression of (ii) + (iii) fitted on validation only. Family **H6**: fusion vs MT-GN15 macro-F1, paired speaker bootstrap. Adoption rule (fixed now): fusion is served if validation macro-F1 improves by ≥ 0.01 and the test interval is reported whatever it shows.
  - **Evaluation B: error types, L2-ARCTIC test folds.** Map recognizer outcomes to {correct, substitution, deletion, insertion} and score macro-F1 against the annotations on the test speakers of each existing fold. This is a zero-shot row on the existing L2-ARCTIC ladder (B 0.403 → MT-full 0.577). No selection on test.
  - **Evaluation C: planted reads.** Run all 36 reads. Report, per substitution, how often the recognizer hears the planted phone (e.g. D for DH) on planted vs normal reads, and whether fusion flags the target. This is the direct test of the demo's worst result.
  - **Evaluation D: wrong-sentence guard.** Phone error rate (PER) of recognized vs canonical. Choose a PER threshold on the existing tuning set (`mismatch_selection.csv`), report on the untouched validation set (`mismatch_validate_*`) against the current guard: catch rate and false-alarm rate. Adoption rule: replace or combine with the current guard only if the catch rate is higher at a false-alarm rate no worse.
  - **Evaluation E: alignment check.** Use CTC forced alignment (`torchaudio.functional.forced_align`) of the canonical phones and measure the largest boundary disagreement with MFA per clip. Report on the 30 `align_sensitivity` clips plus failure clip `096490020`. Descriptive only (n = 31); adopt a warning only if it catches the known bad clips with at most 2 false alarms, and say how small the check is.
  - Known risk to state: a recognizer trained on mostly native speech tends to "hear" the intended phone, so it under-reports errors. If Evaluation C shows this, it is a finding, not a failure to hide.
- **Deliverable:** `phone_recognizer.py` with tests, `results/tables/s11/us114_*.csv` (A–E), a new casebook case 9 ("substitutions the model cannot hear"), and updates to cases 8 and the wrong-sentence section of `us92_no_participants.md`.

**Rules made precise (Sun Nov 29, written before the recognizer was run on any audio; they fill gaps and change none of the bullets above).**
- *Recognizer.* One model, chosen now: `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0, fine-tuned on multilingual Common Voice; the model card gives no languages or hours). `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (also Apache-2.0) is run only if `lv60` fails a check (a vocabulary that cannot reach all 39 phones, or a failed load); it is never chosen by its scores. Both cards were read on 2026-11-29 and go into `docs/model_card.md` in US 11.9.
- *IPA to ARPAbet.* A fixed table in `src/features/phone_recognizer.py`, tested so that every one of the 39 phones is reachable. Unmapped tokens become `<unk>` and are counted (`coverage.json`). Stated ambiguities, not tuned: flap `ɾ` to D, `a` to AA, glottal stop unmapped.
- *Alignment.* Levenshtein, all costs 1, ties prefer match or substitution, then deletion, then insertion. No near-equivalent phones are merged. A canonical phone is a "mismatch" if it was substituted or deleted. Stress is ignored.
- *GOP.* Primary `gop_mean` = mean over the MFA frames of the phone of log(share + 1e-8), share = the phone's token mass divided by the non-blank mass of the frame. `gop_max` is a sensitivity row only.
- *Evaluation A* (`s11_phone_recognizer_eval.py`). Systems: MT-GN15 seed-0 probability (`mt`), recognizer mismatch (`mismatch`), `-gop_mean` (`gop`), and fusion (`fusion` = logistic regression, C = 1, on [logit(probability), `gop_mean`, mismatch]). Every threshold maximises macro-F1 on the speakers it is chosen on. The validation comparison is **leave-one-speaker-out** (19 folds, refitting both the model and the threshold), so no system is judged on speakers it was tuned on. **Fusion is adopted if its leave-one-speaker-out validation macro-F1 is at least 0.01 above `mt`.** Adopted or not, the test numbers are reported: speaker-bootstrap intervals for every system and the paired difference fusion minus `mt` (H6). The model and thresholds used on test are fitted once on all 19 validation speakers.
- *Serving.* Adoption here means "passes the rule". Putting a second 300 M-parameter model into the live app (download, CPU time per request, a new response field) is US 11.7, and is decided there with a measured latency.
- *Order.* Evaluations C, D, E and B need the planted reads, the existing mismatch sets, the 30 alignment clips and the L2-ARCTIC folds; their exact scoring code is written and logged here before they are run.

**Evaluation C scoring rules (Sun Nov 29, written before the planted reads were run through the recognizer).** Code: `src/evaluation/s11_phone_recognizer_planted.py` (`run`, `summarize`; 3 tests). Each of the 36 reads goes through `POST /assess` as in `planted_check`, so canonical phones, MFA segments and MT-GN15 probabilities are the demo's; the same audio then goes through `lv60`. Target phone = first phone of the target word whose base label is the planted phone; every other phone is a control. Systems per phone: `mt` (probability above the served 0.075 threshold), `mismatch` (substituted or deleted), `fusion` (the Evaluation A coefficients and threshold, fitted on validation only). "Heard as planted" = substitution whose heard phone is the planted one (D, W, S, T, IY, SH). Reported per substitution and condition (3 reads per cell, 18 per condition): counts of targets flagged by each system, counts heard as planted, control phones flagged per read. Counts only, no intervals, no test: one speaker imitating errors tests whether the channel responds, not its accuracy.

**Evaluation D scoring rules (Sun Nov 29, written before the recognizer was run on the 101 mismatch clips).** Code: `src/evaluation/s11_phone_recognizer_guard.py` (`run`, `analyze`; 4 tests). Same clips, pairs and shifts as `mismatch_check` (matched = clip against its own sentence; mismatched = against the sentence 7, 19 or 31 positions along). PER of a pair = Levenshtein distance between the recognized phones of the clip and the canonical phones of the prompt, over the number of canonical phones. Threshold chosen on the tuning set (`mismatch_selection.csv`, 52 clips) at the 95th percentile of matched PER; nothing is fitted on the validation set. Reported on the validation set (`mismatch_validate_*`, 49 matched and 147 mismatched pairs) for three systems: `guard` (frozen current rule, reproduced as 6/49 false alarms and 139/147 caught), `per` (replace) and `either` (guard OR per, combine), with Wilson intervals. Adoption: replace or combine only if catch rate is higher at a false-alarm rate no worse than the current guard's. Mismatches are synthetic (a real clip scored against another sentence), as in Sprint 10.

*Evaluation D result (validation set, 49 matched and 147 mismatched pairs).* PER threshold 0.808 (tuning-set 95th percentile of matched PER; median PER 0.30 matched, 0.95 mismatched). Current guard: catches 139/147 (94.6%), false alarms 6/49 (12.2%). PER alone: catches 139/147 (94.6%), false alarms 4/49 (8.2%). Guard OR PER: catches 147/147 (100%), false alarms 9/49 (18.4%). By the rule fixed beforehand (higher catch rate at a false-alarm rate no worse) **neither is adopted**: PER ties on catch rate, and the combination raises catch rate only by raising false alarms above the guard's. The false-alarm difference between PER alone and the guard (4 vs 6 of 49) is well inside the Wilson intervals (PER 3 to 19%, guard 6 to 24%). The guard stays as is. Possible note for the report: the recognizer finds the same wrong-sentence clips by an independent route, which is some corroboration for the guard.

**Evaluation E scoring rules (Sun Nov 29, written before the recognizer was run on the alignment clips).** Code: `src/evaluation/s11_phone_recognizer_align.py` (`run`, `summarize`; 6 tests). Correction to the bullet above: `align_sensitivity.csv` has 30 rows and already contains `096490020`, so n = 30, not 31. Alignment under test = the live MFA TextGrid the demo uses. CTC forced alignment is a numpy Viterbi over the recognizer log-posteriors (same result as `torchaudio.functional.forced_align`, no extra dependency); each canonical phone is mapped to the recognizer token with the largest posterior mass in the clip, phones with no token are skipped; a phone's CTC time is the middle of its frames. Disagreement of a phone = 0 if the CTC time lies inside the MFA interval, else the distance to the nearest edge; clip disagreement = the maximum. **Warning rule fixed now: flag a clip at 0.30 s or more.** Known bad clip = `096490020` only; any other flagged clip counts as a false alarm even if its live and stored MFA alignments also disagree (listed with its Sprint 9 boundary difference). Adopt a warning only if the known bad clip is flagged with at most 2 false alarms. Descriptive only: n = 30, one known bad clip. Also reported: Spearman correlation of clip disagreement with the Sprint 9 live-vs-stored boundary difference.

*Evaluation E result (30 clips, warning at 0.30 s).* Flagged: 5 of 30. The known bad clip `096490020` is flagged (disagreement 0.35 s, just over the line; its live-vs-stored MFA difference is 0.98 s). Four other clips are flagged: `096130002` (1.33 s; live-vs-stored MFA only 0.15 s), `007390019` (0.52 s; MFA 0.24 s), `096230016` (0.50 s; MFA 0.19 s), `010610067` (0.46 s; MFA 0.61 s). That is 4 false alarms against the allowed 2, so **no warning is adopted**. Spearman correlation of clip disagreement with the Sprint 9 boundary difference is 0.60 (n = 30). Reading: the CTC timing agrees with MFA for most clips (16 of 30 below 0.03 s), but CTC spikes are not boundary-accurate (the largest disagreement, 1.33 s, is on a clip whose two MFA alignments agree within 0.15 s), so the check is a rough detector, not a second aligner. The failure clip sits barely over the threshold, which would not survive a small change of rule; with n = 30 and one known bad clip this is descriptive only.

**Evaluation B scoring rules (Sun Nov 29, written before the recognizer was run on any L2-ARCTIC audio).** Code: `src/evaluation/s11_phone_recognizer_l2.py` (`run`, `score`; 5 tests), `scripts/lab/s11_us114_l2arctic.sh`. Units = exactly the rows of the existing `l2_phone` task (corpus `arctic`, silence excluded: 120,243 units, 3,599 utterances, 24 speakers), labels = its `error_class` (correct, substitution, deletion, addition). Every speaker is a test speaker in exactly one of the four folds, so one pass scores each fold's test speakers once; nothing is trained or tuned. Canonical sequence of an utterance = `cpl_base` of its non-addition units. The recognizer sees only the audio. Per unit: slot unit gets match to correct, substitution to substitution, deletion to deletion from the Evaluation A alignment; an addition unit sits in the gap before canonical slot k, and the j-th addition unit of a gap is predicted `addition` if the recognizer has more than j insertions in that gap, else `correct`. Headline = pooled 4-class macro-F1 with a 500-draw speaker bootstrap (seed 0), plus per-class precision, recall and F1 and the mean of the four folds. Compared with the ladder (B 0.403, F 0.523, FT-base 0.559, FT-stab 0.576, MT-full 0.577), stating that the trained models are given the annotated unit boundaries and only classify them, while the recognizer must find the errors from audio and text alone. Descriptive extras: recognizer insertions in gaps with no annotated addition (unscored false alarms), and the share of correctly detected substitutions where the heard phone equals the annotators' perceived phone. Sanity check of the protocol (run on the device with the annotators' own perceived phones as the "recognizer output"): pooled macro-F1 0.888, so that is the ceiling of this scoring scheme, not 1.0 (ties in the Levenshtein alignment and additions it cannot place).

*Evaluation B result (zero-shot, 120,243 units, 3,599 utterances, 24 speakers; inference on the lab RTX 5090, job 499).* Pooled 4-class macro-F1 **0.506** (speaker-bootstrap 95% interval [0.481, 0.523]); mean of the four folds 0.506 (0.489 to 0.519). Ladder for comparison: baseline B 0.403, frozen F 0.523, FT-base 0.559, FT-stab 0.576, MT-full 0.577. So the recognizer, with no training on L2-ARCTIC, is clearly above the traditional baseline and about level with the frozen WavLM system (its interval reaches 0.523), and below every fine-tuned system. Per class (precision / recall / F1): correct 0.88 / 0.90 / 0.89; substitution 0.28 / 0.24 / 0.26; deletion 0.30 / 0.30 / 0.30; addition 1.00 / 0.40 / 0.58. Reading and caveats: (1) the addition row is flattered by the protocol: an addition can only be predicted where an annotated addition unit exists, so its precision is 1.00 by construction (the trained models get the same unit positions); without it the other three classes average 0.48. (2) Recognizer insertions in gaps with no annotated addition are not scored (2,191 of them), another unscored cost of the recognizer. (3) Substitution is weak: of 14,098 true substitutions only 3,362 were found, and 7,861 correct phones were called substituted; when it does find one, its heard phone equals the annotators' perceived phone 56% of the time. (4) Confusion (rows true, columns predicted: correct, substitution, deletion, addition): correct 91,831 / 7,861 / 1,941 / 0; substitution 10,227 / 3,362 / 509 / 0; deletion 1,730 / 663 / 1,027 / 0; addition 651 / 0 / 0 / 441. No error-type claim beyond this ladder row; the sanity ceiling of the scoring scheme is 0.888.

**Status (Sun Nov 29, 2026): US 11.4 Evaluations A to E all run.** Files: `src/features/phone_recognizer.py` (map, CTC decoding, alignment, PER, GOP, `fusion_from_decision`; 29 tests), `src/evaluation/s11_phone_recognizer_run.py` (inference), `src/evaluation/s11_phone_recognizer_eval.py` (Evaluation A; 9 tests), `scripts/lab/s11_us114_so762.sh`. Inference ran on the lab RTX 5090 (job 492); coverage 82 of 392 recognizer tokens map to ARPAbet.

*Evaluation A result (test, 2,500 utterances, 47,369 phones, 125 speakers; speaker-bootstrap 95% intervals).*

| System | Macro-F1 | Precision | Recall | AUROC |
|---|---|---|---|---|
| MT-GN15 | 0.654 | 0.480 | 0.252 | 0.895 |
| Recognizer mismatch | 0.517 | 0.118 | 0.905 | 0.805 |
| GOP (`gop_mean`) | 0.598 | 0.191 | 0.324 | 0.785 |
| **Fusion** | **0.666** | 0.563 | 0.257 | 0.921 |
| `gop_max` (sensitivity only) | 0.623 | 0.227 | 0.396 | 0.864 |

Fusion adopted by the rule (leave-one-speaker-out validation macro-F1 +0.0316 over `mt`, needed 0.01). **H6: fusion minus MT-GN15 = +0.0121 macro-F1 [+0.0045, +0.0200], p < 1/500.** Fusion weights on standardised features: logit(prob) 0.99, `gop_mean` -0.28, mismatch 0.91; threshold 0.352. Reading: the gain is statistically clear but small (precision 0.48 to 0.56 at about equal recall, 0.25). The recognizer alone is a high-recall, low-precision detector (flags 32% of phones). `gop_max` beats `gop_mean` by a wide margin, but `gop_mean` was fixed beforehand and `gop_max` was not allowed to select; switching would be a labelled post-hoc extra. Fusion was scored at the macro-F1 operating point, not the F2 point of US 11.2; a fusion-at-F2 test would be a new test look and was not done. Serving the recognizer is decided in US 11.7 with measured latency. Evaluation D done (not adopted); Evaluation E done (not adopted); All five evaluations reported above; remaining US 11.4 work is the casebook case 9, `docs/model_card.md` entries and updates to case 8 and `us92_no_participants.md` (US 11.9), and the serving decision (US 11.7).

*Evaluation C result (Sun Nov 29, descriptive counts, 3 reads per cell, one speaker).* Target phone flagged, planted reads (18): MT-GN15 0, recognizer mismatch 12 (10 heard as exactly the planted phone), fusion 0. Normal reads (18): MT-GN15 1, mismatch 0, fusion 0. Per substitution, mismatch on planted targets: DH to D 1/3, V to W 2/3, TH to S 2/3, TH to T 3/3, IH to IY 3/3 (1 heard as IY), CH to SH 1/3. Control phones: fusion flagged 0 in either condition; mismatch hit 10 to 11% of control phones in both conditions (42/378 normal, 38/378 planted); MT-GN15 flagged 2 in planted reads. Reading: the recognizer does respond to the planted errors (12/18 against 0/18 on the same targets in normal reads), but the adopted macro-F1 fusion never fires on them, because its threshold (0.352) is set for precision and a mismatch alone cannot lift a very low MT probability over it. So the adopted fusion does not fix the demo's worst result; the recognizer's value for that case is the "heard /x/" display, not the flag. Any recall-oriented fusion threshold would be a new system and a new test look.

---

## Sprint 11.5 — Context-Aware Word and Phone Heads (Tue Dec 1 – Fri Dec 4, GPU)

**US 11.5** — As the researcher, I want word and phone heads that see the whole phone sequence, so that I can test whether lack of context explains the gap to GOPT at word and phone level.
- Tasks:
  - Implement `ContextPhoneHead` in `src/models/multitask.py`: phone tokens = pooled phone vector (existing layer-weighted sum) + canonical phone embedding + position embedding, passed through a 2-layer, 4-head transformer encoder (d = 256, dropout 0.1). The phone heads read the token outputs; word heads read the mean of their phones' token outputs concatenated with the existing word pooling. Sentence heads and everything else are unchanged.
  - Optional input (variant `ctx+gop`): the US 11.4 GOP score and recognizer outcome per phone as extra token features. Precompute for train/val/test once (GPU inference, under 1 h expected; measure).
  - Unit tests: shapes for utterances of 1 and many words; padding mask; a phone's output changes when a neighbour changes (context works) and does not change when padding changes.
  - Variants (same recipe as MT-GN15: GradNorm α 1.5, same epochs, LR, early stopping, seeds): `ctx`, `ctx+gop`. Scheduling follows the US 11.0 rule.
  - **Selection rule (fixed now):** a variant is eligible if, on validation (seed 0, or the 3-seed mean if all seeds ran), it improves **word_accuracy PCC or phone_score PCC by ≥ 0.01** over MT-GN15 and no head's validation metric is worse by more than 2 % relative. If both are eligible, pick the larger summed gain on the two target heads. If none is eligible, no test run is made, and the validation table is the result.
  - The selected variant gets 3 seeds and **one** test evaluation: paired speaker bootstrap vs MT-GN15 on all 7 heads, family **H7** (7 tasks, Holm). Also add it to the external benchmark (US 11.1).
  - If it is selected and the parity check passes, it becomes the served model. Otherwise MT-GN15 stays served.
- **Deliverable:** `results/tables/s11/us115_val_screen.csv`, `us115_test.csv` (if run), figure F10 (per-head change vs MT-GN15 with intervals), new casebook case or case 7/9 update.

**US 11.5 design as built, and scoring rules (Mon Nov 30, written before any variant was trained).** Code: `src/models/context_head.py` (`ContextBlock`, `batch_context`, `gop_extras`), `src/models/multitask.py` (`MultiTaskModel(..., ctx=...)`, `collate_mt(..., ctx=...)`; the context parameters join the head optimiser group, its own layer-weighted sum is `alpha.ctx`), variants `ctx` and `ctxgop` in `configs/multitask.yaml`, screen `src/evaluation/s11_ctx_screen.py`, lab script `scripts/lab/s11_us115.sh`; 17 + 8 tests, run with torch in the cloud workspace; the Mac run is yours.
- *Model.* One phone token per canonical phone = layer-weighted phone vector (a separate learned layer weighting from the heads', initialised uniform) + the phone's side features (the 47 columns of `so762_phone_side_X`, which already hold the one-hot of the 39 phones, the word-boundary flags and the duration; this is the plan's "canonical phone embedding") [+ for `ctxgop`: standardised `gop_mean` and recognizer mismatch of the phone, from the US 11.4 `lv60` files]. Linear to d = 256 + LayerNorm + learned position embedding (clamped at 160) + 2-layer, 4-head, pre-norm transformer (dropout 0.1, padding masked, one utterance per sequence). `phone_score` and `phone_mispron_t1.0` read [their existing input, token output]; `word_accuracy` reads [its existing input, mean of the token outputs of its phones]; the four sentence heads are unchanged. Word index of every phone: the phone table's `word_idx`, checked to equal the word table's 0..n-1 for all 5,000 utterances.
- *Recipe.* MT-GN15 unchanged (GradNorm alpha 1.5, same epochs, learning rates, early stopping, `mean_rel` checkpoint); the context parameters train at the head learning rate. `ctxgop` GOP features for the training speakers come from the same pretrained recognizer as validation and test (it never saw SpeechOcean762 labels), run once by the lab script (`--split train`, new in `s11_phone_recognizer_run.py`).
- *Schedule (US 11.0 rule).* All variants with seeds 0 to 2, two lanes on one card (`ctx` | GOP precompute then `ctxgop`). Reference = the existing `mt63_gradnorm_a15` seeds 0 to 2.
- *Screen (the rule above, made executable and unchanged).* Per head, validation error = RMSE (regression heads) or 1 - macro-F1 (`phone_mispron_t1.0`, as the job's own validation score); target heads also validation PCC. Seeds compared = seeds that exist for both the variant and MT-GN15 (3-seed mean if all ran). Eligible if `word_accuracy` or `phone_score` PCC rises by at least 0.01 and no head's error is more than 2 % (relative) above MT-GN15's; larger summed PCC gain on the two targets wins; none eligible means no test run. Output: `results/tables/s11/us115_val_screen.csv` (+ `_per_seed.csv`, `us115_decision.json`). Test numbers are not read by the screen.
- *Not changed by this implementation:* family H7 and the single test look for the selected variant (3 seeds, paired speaker bootstrap vs MT-GN15 on all 7 heads, Holm); parity check before serving.

**US 11.5 validation result (Sun Nov 29, job 507, `cbu-5090-right`, 35 min for 6 jobs, 53 s/epoch with two lanes, peak 8.5 GB; `results/tables/s11/us115_val_screen.csv`, `us115_decision.json`).** Three seeds each, compared with the three MT-GN15 seeds. Validation PCC and error (RMSE; 1 - macro-F1 for the mispronunciation head):

| variant | word_accuracy PCC (MT-GN15 0.496) | phone_score PCC (0.563) | heads more than 2 % worse | eligible |
| --- | --- | --- | --- | --- |
| `ctx` | 0.524 (+0.028) | 0.543 (-0.021) | `phone_score` RMSE +2.7 % | no |
| `ctxgop` | 0.574 (+0.079) | 0.577 (+0.013) | `sent_fluency` +4.5 %, `sent_prosodic` +3.6 %, `sent_total` +3.8 % | no |

**By the rule fixed before training, no variant is eligible, so there is no test run and MT-GN15 stays served.** Reading (not part of the rule): the recognizer features carry the gain (word PCC +0.079, mispronunciation macro-F1 0.689 to 0.714 on validation), the context head alone helps words and hurts phones, and with `ctxgop` the sentence heads lose 3.6 to 4.5 % RMSE: the same sharing cost found in US 6.2/6.3, now caused by giving the shared encoder a word/phone path that pulls harder. Validation is 19 speakers, so the +0.079 is an upper-bound-ish estimate until tested.

**US 11.5 post-hoc candidate and its rules (Sun Nov 29, written before it was trained; labelled post-hoc: it was chosen after seeing the validation screen above).** Candidate `ctxgop_wp`: `ctxgop` trained on the three word / phone heads only (`word_accuracy`, `phone_score`, `phone_mispron_t1.0`), to remove the sentence-head cost. The final system would be a **two-encoder composite**: sentence heads from MT-GN15 unchanged, word and phone heads from `ctxgop_wp`. Ablation `wp` (same three heads, GradNorm alpha 1.5, no context head, no GOP) separates "no sentence heads" from "context + recognizer features"; it is reported and never selected. Seeds 0 to 2 each, `scripts/lab/s11_us115_wp.sh`, screen `s11_ctx_screen --variants ctxgop_wp wp --heads wp --stem us115_wp`.
- *Rule (same thresholds as above, fixed now):* `ctxgop_wp` is eligible if `word_accuracy` or `phone_score` validation PCC rises by at least 0.01 over MT-GN15 (same seeds) and none of the three heads has more than 2 % higher validation error. The sentence heads are MT-GN15's, so they cannot get worse. If not eligible: no test run, reported as a second negative result.
- *If eligible:* one test evaluation of the composite (3 seeds, paired speaker bootstrap against MT-GN15 on the three heads, family H7 with Holm over the heads tested in US 11.5 and 11.6), then a serving decision that weighs the second encoder's latency and memory (US 11.7). The 0.01 and 2 % thresholds and the single test look are unchanged; what is new is that the winning candidate was proposed after the first screen, so its validation gain is reported with that caveat.

**US 11.5 post-hoc screen result (Sun Nov 29, job on `cbu-5090-right`; `results/tables/s11/us115_wp_val_screen.csv`, `us115_wp_decision.json`).** Validation, 3 seeds, against MT-GN15:

| variant | word PCC (0.496) | phone PCC (0.563) | head errors | eligible |
| --- | --- | --- | --- | --- |
| `ctxgop_wp` | 0.574 (+0.078) | 0.569 (+0.006) | word RMSE -6.1 %, phone RMSE -0.3 %, mispronunciation 1 - F1 -2.1 % | **yes** |
| `wp` (ablation, no context, no GOP) | 0.508 (+0.013) | 0.556 (-0.008) | mispronunciation 1 - F1 **+3.2 %** | no |

`ctxgop_wp` passes by the word head alone (phone PCC +0.006 is below the 0.01 bar). The ablation shows that dropping the sentence heads on its own gives little (+0.013 word PCC) and costs the mispronunciation head; nearly all of the gain needs the context head with the recognizer features.

**US 11.5 test rules (Sun Nov 29, written before the test predictions of `ctxgop_wp` were read).** One test evaluation, `src/evaluation/s11_ctx_test.py`, refuses to run twice (`--force` is a deliberate second look and would be reported as such). The test predictions already sit in the job files (every job writes them); this is the first time they are read.
- *System compared:* the composite (word / phone heads of `s11_ctxgop_wp`, sentence heads of MT-GN15 unchanged, so those four are identical to MT-GN15 by construction and are not tested) against MT-GN15, seeds 0 to 2 averaged per row as in every earlier table, the same validation-chosen decision rule for the classifier (`build_system`), the same rows and speakers.
- *Primary metric of H7:* PCC for the regression heads (the metric of the GOPT comparison and of the eligibility rule), macro-F1 for `phone_mispron_t1.0`; RMSE is reported with its own paired interval as secondary. Paired speaker bootstrap, 2,000 resamples, the project bootstrap seed, 95 % percentile interval and two-sided p.
- *Family:* H7 has 7 tests per variant tested; the four sentence heads are identical, so only three tests are run, and Holm is applied with the registered family size of 7 (the four untested heads count as p = 1), which is conservative. A variant tested in US 11.6 enlarges the family to 7 per variant.
- *Reading rule:* a head improves if its interval excludes 0 in the good direction and Holm-adjusted p < 0.05; "no significant change" otherwise. Nothing selects on test: the composite is **served only if** word PCC improves by that criterion, no tested head is significantly worse, the parity check passes and the latency and memory of the second encoder are acceptable (US 11.7).

**US 11.5 test result (Sun Nov 29, run once on the Mac, `results/tables/s11/us115_test.csv`, `us115_test.json`, 2,000 paired speaker resamples, 3 seeds averaged; composite = `ctxgop_wp` word / phone heads + MT-GN15 sentence heads).**

| head | metric | MT-GN15 | composite | delta [95 % interval] | p (Holm over 7) | reading |
| --- | --- | --- | --- | --- | --- | --- |
| word_accuracy | PCC | 0.4615 | 0.5750 | **+0.1135 [+0.0863, +0.1412]** | < 1/2000 (< 0.004) | better |
| phone_score | PCC | 0.5628 | 0.5832 | +0.0204 [-0.0003, +0.0404] | 0.275 | no significant change |
| phone_mispron_t1.0 | macro-F1 | 0.6807 | 0.7169 | **+0.0362 [+0.0168, +0.0567]** | < 1/2000 (< 0.004) | better |

Word RMSE 1.607 to 1.476 (delta -0.131 [-0.172, -0.090]); phone RMSE 0.305 to 0.299 (-0.006 [-0.011, -0.0004], raw p 0.035, not significant after Holm). The four sentence heads are MT-GN15's own. Reading: the word-level gain is large and clear; its point estimate (0.575) is above GOPT's published 0.533, but the composite's own interval is not yet in the benchmark table, so "above GOPT" is not claimed until it is (US 11.1 update). **Resolved Tue Dec 1 (US 11.9):** the composite's own intervals are word PCC 0.575 [0.508, 0.625] and phone PCC 0.583 [0.528, 0.627]; GOPT's published 0.533 and 0.612 lie inside them, so the verdict is not distinguishable on both heads and "above GOPT" is not claimed. The phone-score gain is small and its interval touches 0. The mispronunciation macro-F1 here (0.681 to 0.717) is the 3-seed average with the validation-chosen decision rule, so it is not comparable with the seed-0 numbers of US 11.4 (0.654 to 0.666). The gain uses the recognizer features, so it is not independent of the US 11.4 fusion: the two are alternative ways of using the same recognizer. Whether this is served depends on US 11.7: the composite needs the second encoder and the recognizer (about 1.2 GB) at inference, so latency and memory are measured first.

**US 11.6 design and rules (Sun Nov 29, written before any variant was trained).** Code: `ccc_loss` and the `train.ccc` hook in `src/models/multitask.py` (L = MSE + 0.5 (1 - CCC) on `word_accuracy` and `phone_score`, CCC on the train-standardised scale over each batch's rows; one lambda only, stated as a limitation), variants `ccc` (MT-GN15 recipe, seven heads; the plan's `base+ccc`, since plain `ctx` was not eligible) and `ctxgop_wp_ccc` (the post-hoc composite recipe plus CCC), `src/evaluation/s11_ccc_screen.py`, `scripts/lab/s11_us116.sh`, 3 + 4 tests (run here with torch).
- *Matched references* (same architecture and seeds, only the CCC term differs): `ccc` against `mt63_gradnorm_a15`; `ctxgop_wp_ccc` against `s11_ctxgop_wp`.
- *Rule (as planned, made executable):* eligible if the validation slope (cov(y, p) / var(y)) rises by at least 0.05 on **both** target heads and each head's validation RMSE rises by no more than 3 % (relative). Both candidates eligible: the larger summed slope gain wins. PCC and the other heads are reported, not used. Not eligible: no test run, a reported negative result.
- *Test (if eligible):* once, against the matched reference and against the served MT-GN15, slope, lowest-bin bias, RMSE, PCC, low-word recall at the US 11.2 band, paired speaker bootstrap, Holm over the registered H7 family (7 tests per variant tested), side by side with the US 11.3 post-hoc map in one table.

**US 11.6 validation result (Sun Nov 29, lab job, 3 seeds each; `results/tables/s11/us116_val_screen.csv`, `us116_decision.json`).** Validation slope of the prediction on the expert score (1 = no compression) and RMSE, against the matched reference:

| variant (reference) | word slope | phone slope | word RMSE | phone RMSE | eligible |
| --- | --- | --- | --- | --- | --- |
| `ccc` (MT-GN15) | 0.382 to 0.407 (+0.025) | 0.451 to 0.478 (+0.028) | +1.3 % | +0.7 % | no: slope gain below 0.05 on both heads |
| `ctxgop_wp_ccc` (`ctxgop_wp`) | 0.456 to 0.496 (+0.039) | 0.460 to 0.510 (+0.04999) | **+3.13 %** | +1.8 % | no: word slope gain 0.039 < 0.05 and word RMSE above 3 % |

**By the rule fixed before training, no CCC variant is eligible: no test run, and the training-time fix is a negative result.** Reading: a single lambda of 0.5 moves the validation slope by 0.025 to 0.05, far less than the compression itself (slopes 0.38 to 0.46 on validation, 0.26 to 0.32 on test for MT-GN15), and PCC does not move (+0.003 to +0.007, word PCC -0.009 for `ctxgop_wp_ccc`). The phone slope of `ctxgop_wp_ccc` misses the bar by 0.00001 and its word RMSE misses by 0.13 points of a percent; the rule is not bent for near misses. Only one lambda was tried (stated limitation), so this says CCC at 0.5 is too weak to matter, not that no larger weight could help. Neither the post-hoc maps of US 11.3 nor the CCC loss produced a fix, so casebook case 7 stays open with two measured, not-adopted attempts behind it (rendered in case 7, Sprint 11 update).

---

## Sprint 11.6 — Correlation Loss Against Compression (runs with 11.5, GPU)

**US 11.6** — As the researcher, I want to test a training-time fix for low-score compression, so that case 7 has both a post-hoc and a training-time answer.
- Tasks:
  - Add a **concordance correlation coefficient (CCC) loss** term to the `word_accuracy` and `phone_score` regression losses: L = MSE + λ(1 − CCC), λ ∈ {0.5} (one value only, stated as a limitation). CCC penalises both low correlation and shrunken variance.
  - Variant `ctx+ccc` (or `base+ccc` if US 11.5 is not eligible on validation), trained inside the same job set and schedule as US 11.5.
  - **Selection rule (fixed now):** eligible if validation slope on both target heads rises by ≥ 0.05 and validation RMSE on each rises by no more than 3 % relative. Test once if eligible, reported in family H7 alongside US 11.5 (Holm over the tested variants × heads).
  - Compare with US 11.3 on the same test measures (slope, low-bin bias, RMSE, low-word recall) in one table.
- **Deliverable:** `results/tables/s11/us116_*.csv`, a combined post-hoc vs training-time row in the casebook for case 7.

---

## Sprint 11.7 — Demo Upgrades (Wed Dec 2 – Thu Dec 3)

**US 11.7** — As a viewer of the final video, I want to see the model beat the baseline and name the wrong sound on a live recording, so that the main findings are visible in the system itself, not only in a table.
- Tasks:
  - **Baseline side by side:** serve the B system (MFCC + prosody + pause features, already computed in `src/serving/side_features.py`) behind `POST /assess?compare=baseline`. Show both sets of sentence scores in two columns, with a short label: "traditional features" vs "pretrained model".
  - **"Heard as" detail:** in `WordDetail.tsx`, show the US 11.4 recognizer outcome per phone ("expected TH, heard S"), only when US 11.4 was evaluated. Wording follows the existing hedged style ("may have sounded like").
  - **Sensitivity slider** from US 11.2 (if not already done there).
  - **Alignment / wrong-sentence warnings** from US 11.4 D–E, only if adopted by their rules.
  - Tests: API test for `compare=baseline` with fakes; front-end tests for the new components; extend the Playwright smoke test.
  - Tag `demo-v1.1` once green.
- **Deliverable:** updated app, `docs/us91_frontend.md` and `us91_backend.md` sections for the new features, tag `demo-v1.1`.

### US 11.7 — scope decisions and status (Tue Dec 1)

Decided with Chris before building: (1) **B is served at all three levels** (sentence, word, phone), by refitting the selected models once and saving them (Sprint 3 kept predictions only); (2) **the composite is served only if the measurement says so**, and the serving code for it does not exist yet (second encoder, context-head inference, recognizer GOP at inference), so the default outcome is "composite stays an offline result"; (3) "heard as" is informational and the flag threshold stays 0.075 (the US 11.4 fusion is adopted by its rule but not served: it would let the recognizer move the flag).

Built (device, uncommitted until Chris commits): `src/serving/baseline_features.py`, `baseline.py`, `heard.py`, `src/models/baseline_serving_fit.py`, `src/serving/time_us117.py`; `compare` plumbing in `api.py`, `assessment.py`, `schemas.py`, `settings.py`, `bootstrap.py`, `errors.py` (`compare_unavailable`); front end `Comparison.tsx`, heard-as wording in `WordDetail.tsx`, toggle in `App.tsx`. The sensitivity slider was already done in US 11.2.

Checked in the build environment: serving tests with fakes (compare, heard-as never changes a score or flag, unknown comparison, baseline absent), feature widths and scorer tests, 42 Vitest tests, `tsc --noEmit`, 4 Playwright smoke tests. **Not yet run (needs the Mac, data and the lab artefacts):** the feature parity test against the stored tables (`tests/test_baseline_parity.py`), the B fit (`python -m src.models.baseline_serving_fit`), the CPU timing (`python -m src.serving.time_us117`), and the live check with a real recording. Tag `demo-v1.1` only after those and the full suites are green.

Update (Tue Dec 1, afternoon): B fitted (29 MB bundle), feature parity test passed on the Mac, timings measured (table in `docs/us91_backend.md`: every component well under a second, memory 0.5 to 1.4 GB). **Composite serving decided: not served** (Chris chose to keep MT-GN15 and spend the day on the freeze and video; the cost objection was removed by the timings, the missing serving path is the reason). A live test showed all words banded "needs practice" for B because the pretrained model's tuned cut-offs were applied to it; B now uses the plain 5 and 8 cut-offs. The sensitivity slider range was extended to 0.001, its chosen value now persists across recordings, and the page shows the highest mispronunciation probability so a model that is confident can be told from a slider that is too short.

---

## Sprint 11.8 — Test-Time Speaker Normalisation for Child/Teen Speech (could; Thu Dec 3)

**US 11.8** — As the researcher, I want to try the inverse of the failed Sprint 8 augmentation (normalise child speech at test time instead of making adult speech child-like), so that the child/teen negative result is tested from one more direction.
- Tasks:
  - Implement a frequency-warping (VTLN-style) or formant-shift transform applied to child/teen recordings before the encoder, using the Sprint 8 augmentation code in reverse.
  - **Rule fixed now:** choose the warp factor from {0.85, 0.90, 0.95} on validation child/teen speakers only, by `phone_mispron_t1.0` macro-F1; adopt only if the validation gap shrinks by ≥ 0.02 with no adult change. One test run if adopted.
  - Constraint to state: it needs the speaker's age group at inference, which the app does not ask for. This is an analysis, not a served feature.
- **Deliverable:** `results/tables/s11/us118_*.csv`, a casebook case 6 addendum (outcome either way).

---

## Sprint 11.9 — Freeze v2, Documentation and Submission Package (Sat Dec 5)

**US 11.9** — As a grader, I want one consistent, reproducible repository with the new results, so that every number in the video traces back to code and a source table.
- Tasks:
  - Extend `report_final` / `report_final_extra` for tables T7–T10 and figures F8–F10. Register every new number in `numbers.json`; `python -m src.evaluation.audit_numbers` must exit 0.
  - Update `docs/weakness_fix_casebook.tmpl.md` (cases 1, 6, 7, 8, new 9) and re-render it. Update the README headline findings, results table (add PCC column and the GOPT row), "The demo" section and the status line. Update `docs/methodology.md` (families H4–H7, new rules), `docs/REPRODUCE.md` (claim → command rows for every Sprint 11 claim), and `docs/model_card.md` (recognizer licence, new limits, served-model change if any).
  - Repo tidy: move `run_*.sh` from the root to `scripts/lab/` and fix references, and make sure `s8_*.out`, `.DS_Store`, `wandb/` and `dist/` are untracked or excluded.
  - Full `pytest -q` and the Playwright smoke test green. Tag `results-freeze-v2`, merge `sprint11` into `main`.
  - Build the zip with `bash scripts/make_submission_zip.sh --verify`. Confirm it has no audio (including the planted reads), no weights, is under the size limit and that the audit passes inside the unzipped copy. If the served checkpoint changed, upload it to Drive and update the link and sha256 in the README, REPRODUCE and the model card.
- **Deliverable:** tag `results-freeze-v2`, verified zip, updated docs.

**Status (Tue Dec 1, 2026): documents done, freeze steps pending.** Reporting code (`s11_composite_own`, `report_sprint11`, T8 to T10, F9 and F10) ran on the Mac: audit 823 entries, 0 failures; casebook re-rendered (nine cases, 121 numbers). The composite's own intervals: word PCC and phone PCC both contain GOPT's published value, so the verdict is *not distinguishable* on both (no "above GOPT" claim anywhere). README (status, finding 5, PCC table with composite and GOPT columns, GOPT rows, demo extras and limits), `docs/methodology.md` (H4 to H7, Sprint 11 rules), `docs/REPRODUCE.md` (Sprint 11 claim-to-command rows) and `docs/model_card.md` (served model, offline composite, recognizer licence Apache-2.0, new limits) updated. Repo tidy: `run_43` to `run_83` scripts moved to `scripts/lab/` (they `cd` two levels up; references fixed; `run_backend.sh` stays in the root), `s8_*.out` untracked and ignored. Left: full `pytest -q` and Playwright, tag `results-freeze-v2`, merge `sprint11` into `main`, zip with `--verify`. Checkpoint unchanged, so no Drive or sha256 update.

---

## Sprint 11.10 — Final Video (Sun Dec 6 – Tue Dec 8)

**US 11.10** — As a classmate watching the video, I want a 10–15 minute talk with a live demo that shows the findings, including where the system breaks, so that I understand the problem, the result and its limits.
- Tasks:
  - Revise `presentation_script.txt` and the slides, keeping the existing 16-slide arc and the 1/3–1/2 qualitative split:
    - slide 3 (Demo A): planted read with the "heard as" display and the slider;
    - slide 4 (real learners): held-out replay at the new operating point, before/after;
    - slide 5–6 (failures): add the recognizer's alignment / wrong-sentence check result, whatever it was;
    - slide 9 (method): context head and recognizer channel in the diagram;
    - slide 12: add F8 (external benchmark);
    - new slide after 13: word/phone fixes (F9/F10), including any negative results;
    - slide 15: update what worked / what did not / what is next.
  - Every on-screen number from `numbers.json`; re-time the script to 13–14 min.
  - Record the demo segments first (Mon Dec 7 morning), with the live app, real microphone, at least one input made up on the spot, and the baseline side by side. Keep a pre-recorded fallback take for each segment.
  - Record narration, edit, upload to YouTube (unlisted), and check the link in a private window.
  - Post by **Tue Dec 8, 6 pm**: link, slides (PDF + PPTX), zip, and a 2–3 sentence summary.
- **Deliverable:** posted submission. Dec 9 is buffer only.

---

## Sprint 11.11 — Peer Reviews (Wed Dec 10 – Sat Dec 12)

**US 11.11** — As a classmate, I want three specific, kind reviews, so that the 10 peer-review points are earned and the feedback is useful.
- Tasks: watch each assigned video in full; reply with one thing done well, one technical question or suggestion, one clarity suggestion; about 45 minutes each; done by Sat Dec 12, 11:59 pm.
- **Deliverable:** three posted reviews.

---

## Calendar

| day | work | gate |
| --- | --- | --- |
| Sun Nov 29 | US 11.0 (smoke job on the lab, planted reads copied), US 11.1 | Compute log filled; T7 verified against the paper |
| Mon Nov 30 | Validation predictions; US 11.3 selection, then US 11.2; start US 11.4 code | Operating points selected on validation |
| Tue Dec 1 | US 11.2 slider; US 11.4 A–C; US 11.5/11.6 code + unit tests; GOP precompute | **G1:** training jobs submitted by 11 pm |
| Wed Dec 2 | US 11.4 D–E; US 11.7 baseline compare; jobs running | — |
| Thu Dec 3 | US 11.7 finished; US 11.8 if time; validation screen of 11.5/11.6 | **G2:** selection made by 6 pm; seeds 1–2 started if needed |
| Fri Dec 4 | Test evaluation of the selected variant(s); parity check | **Hard stop 6 pm** for anything not tested |
| Sat Dec 5 | US 11.9 | **G3:** audit passes, `results-freeze-v2` tagged |
| Sun Dec 6 | Slides and script | Script timed at 13–14 min |
| Mon Dec 7 | Record demo + narration | All segments recorded with fallbacks |
| Tue Dec 8 | Edit, upload, post by 6 pm | Link opens in a private window |
| Wed Dec 9 | Buffer | Deadline 11:59 pm |
| Dec 10–12 | US 11.11 | Reviews posted |

## Risks

| risk | mitigation |
| --- | --- |
| Training slower than expected on the 5090 | US 11.0 measures first; the seed-0 screening rule; the Fri Dec 4 hard stop |
| IPA → ARPAbet mapping loses phones | Unit-tested map; unmapped symbols counted and reported |
| Recognizer under-reports accented errors | Reported as a finding (Evaluation C); the fusion rule decides serving, not hope |
| New served model breaks the demo | Serving parity check; `demo-v1.0` stays tagged as a fallback; record fallback takes |
| Validation (19 speakers) cannot rank variants (as in case 4) | Rules require margins (≥ 0.01 PCC, ≥ 0.05 slope); a failed rule is a reported result |
| Multiple new families inflate false positives | Each family declared here and Holm-corrected; exploratory results labelled as such |
| Late changes break the numbers audit | No new number enters slides unless it is in `numbers.json`; G3 before recording |

## Comparison families declared in this sprint

| family | comparison | size | story |
| --- | --- | --- | --- |
| H4 | new vs current operating point (phone flag, word band) | 2 | 11.2 |
| H5 | calibrated vs uncalibrated (word, phone) | 2 | 11.3 |
| H6 | late fusion vs MT-GN15, `phone_mispron_t1.0` | 1 | 11.4 |
| H7 | selected context / CCC variant(s) vs MT-GN15 on 7 heads | 7 × variants tested | 11.5, 11.6 |

## Compute log

*(US 11.0. Smoke rows from `logs/s11_smoke_summary.txt`, run Sun Nov 29, 2026, torch 2.14.0+cu130, transformers 5.17.0. Only `cbu-5090-right` was online; `cbu-5090-left` was offline, so the second job shared the same card.)*

| job | GPU | s/epoch | epochs | peak memory | wall time | notes |
| --- | --- | --- | --- | --- | --- | --- |
| smoke MT-GN15, one job, 3 epochs (`scripts/lab/s11_smoke.sh`, job 486) | RTX 5090 (right) | 37 | 3 | 8.0 GB (card 9.6 GB) | 117 s | exit 0; best epoch 2 of 3 |
| smoke MT-GN15, two jobs at once (seeds 0 and 1), 3 epochs | RTX 5090 (right), both on one card | 52 each | 3 | 8.0 and 7.7 GB (card 19.4 GB of 32.6 GB) | 165 s | exit 0/0; 0.71 x the sequential time, so two at once is faster than one after another |

Test baseline, Sun Nov 29, branch `sprint11`, taken after US 11.1 (the only Sprint 11 code so far):

| environment | result |
| --- | --- |
| cloud workspace (Python 3.10, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.7.2, pytest 9.1.1, fastapi, soundfile; **no torch, no librosa**) | 314 passed, 76 skipped (tests that need torch, the aligner or the weights), 1 collection error: `tests/test_baseline.py` imports `librosa`. This run already includes the 12 new US 11.1 tests and the extended audit test, which all pass; the 76 skips and the one error are environment limits, not failures |
| Mac conda environment (`pytest -q`, the full suite) | **passed** (you, Sun Nov 29, after US 11.1 and the US 11.0 scripts). Re-run after the US 11.2 and 11.3 changes below |

**Estimate and schedule (US 11.0 rule applied).** At 37 s/epoch one seed with the full 15 epochs takes about 9 to 10 minutes (the smoke figure includes the cheaper head-only epoch 0, so the real number is a little higher), and 3 seeds one after another about 30 minutes. Two jobs at once run at 52 s/epoch each, about 26 s/epoch effective, and fit in memory (19.4 of 32.6 GB). Even with an assumed 2x slowdown for the context head, the 3 or 4 planned variants (`ctx`, `ctx+gop`, `ctx+ccc`, and `base+ccc` if needed) x 3 seeds come to about 2 hours on one card (12 jobs x 10 minutes), or about 4 hours at the assumed slowdown, so **all variants run with 3 seeds** (no seed-0 screening). Caveats: the context head's speed is not measured yet; `ctx+gop` waits for the US 11.4 GOP precompute; early stopping may shorten runs. Re-check after the first `ctx` job and fall back to seed-0 screening only if one seed takes more than 30 minutes.
