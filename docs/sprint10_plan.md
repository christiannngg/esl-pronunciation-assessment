# Sprint 10 plan: final results package, documentation, report and presentation (US 10.1, 10.2)

**Status:** draft for review, 2026-11-17, written before any Sprint 10 work. Context: `docs/go_forward_plan.md` (sections 4-6), `docs/revised_scope.md` (D2, D9), `docs/midterm_results_report.md` (weakness ledger), `docs/us83_fix_summary.md`, `docs/sprint9_plan.md`, and the Track 2 final rubric.

## 0. State of the repo today (what I found, so the plan starts from facts)

| item                    | finding                                                                                                                                                         | consequence                                                                                           |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Git tree                | `app/` and `docs/us91_frontend.md` are untracked; `src/serving/audio.py` has a 3-line uncommitted change. Last commit is the backend (iteration 2).             | Commit Sprint 9 first (iteration 0)                                                                   |
| Sprint 9 evidence       | I find no `docs/us92_validation.md`, no `docs/us91_app.md`, no walkthrough recording in the repo or project docs.                                               | I need to know where Sprint 9 actually stands (open item O1)                                          |
| README                  | Still says "Sprints 1-5 of 10 complete", Sprint 6 "Next", lists only two tasks in the results table, and points to `docs/methodology.md`, which does not exist. | Full rewrite (iteration 5). This is the largest visible gap for the 4-point reproducibility item      |
| Repo clutter            | `s8_*.out` logs, `dist/*.tar`, `wandb/`, `other/`, `__pycache__` at the root or in docs trees.                                                                  | Tidy and ignore (iteration 5)                                                                         |
| Final-results machinery | `report_us71.py` and `report_us71_pairs.py` already regenerate the midterm tables; `report_us81/82/83.py` do the same for Sprint 8. Nothing combines them.      | Iteration 1 adds one entry point on top, not a new analysis                                           |
| Open limitations        | The optional side experiments (25-epoch `lr` run, low-score loss for W8) have no output tables. I assume they were not run.                                     | They stay documented limitations; no new training in Sprint 10 (D9)                                   |
| Tools on the Mac        | `pdflatex`, `xelatex`, `pandoc`, `node`, `npm` are installed.                                                                                                   | Not needed for a Google Docs report; `pandoc` can still export docs to PDF/markdown for number checks |

## 0a. Status note (Nov 23)

- There are no weekly videos in this course; the only video is the final demo video. Earlier mentions were my mistake and are removed.
- Chris ran the full record-to-results pass in the app on Nov 23 and it works. Two UI issues were reported: the playback bar looked broken (it works outside the VS Code embedded browser; a decoded-WAV fallback was added anyway) and the "clear" word label looked clickable (now styled as a badge, with a hint saying it is a rating).
- The Nov 17-22 work in this plan has not been done yet; the calendar below starts from Nov 24.

## 0b. Re-check on Mon Nov 23 (six days after the plan was written)

| item            | finding                                                                                                                                                                               | consequence                                                                                                                                            |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Sprint 9 code   | The web app and backend are now **committed** (`59990a0`). The app already shows the "estimates, not a grade" note and "might need practice" wording. No tag, so not formally frozen. | Iteration 0 item "commit Sprint 9" is done; freeze it with a tag                                                                                       |
| Iterations 1-3  | No `results/final/`, no `docs/us101_inventory.md`, no casebook, no validation document, no `results-freeze-v1` tag. Only `docs/sprint10_plan.md` is new (untracked).                  | The Nov 17-22 block did not happen in the repo. **The freeze date moves from Nov 22 to Sun Nov 29.** The calendar in section 4 is rewritten from today |
| User validation | You chose **no participants**: held-out real learner speech and planted errors you make yourself (Package B items 1 and 2).                                                           | Iteration 3 is replaced by the "Package B" design below                                                                                                |
| Prompt bank     | `serving/prompts.json` has 16 prompts: 8 from SpeechOcean762 train utterances, **7 from test-speaker utterances** (p04, p05, p07, p08, p13, p14, p15), 1 custom sentence (p16).       | The held-out replay already has real held-out recordings to use                                                                                        |

If any of the missing work exists somewhere outside this repo, tell me and I will not redo it.

## 1. Decisions already fixed (from earlier sprints)

| #   | decision                                                                                                                                                                                      | source                      |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| T1  | **No model work.** Checkpoints and prediction bundles are frozen. Sprint 10 aggregates, explains and communicates.                                                                            | D9, go-forward plan         |
| T2  | **Results freeze Sun Nov 29** (moved from Nov 22 on Nov 23). After it, a number changes only through a logged erratum.                                                                        | go-forward plan, section 0b |
| T3  | Claims follow the evidence: pretrained beats handcrafted (answered), multi-task = parity at lower cost (answered), generalization = speaker-held-out test with subgroup breakdown (answered). | D2, D3                      |
| T4  | The headline weakness case is US 8.3, a **negative result**, reported as such.                                                                                                                | `us83_fix_summary.md`       |
| T5  | The lab account ends **Dec 12**. Everything needed to reproduce the claims must be off the lab before the Nov 22 freeze.                                                                      | Sprint 9 plan, A3           |

## 1b. Answers received 2026-11-17 and what they change

| #   | answer                          | change to the plan                                                                                                                                                                                                                                                                                                                                                                                                                     |
| --- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| O2  | Report is **3-4 pages**         | Body triage as in iteration 4; no assumption of an appendix. Material that does not fit lives in `docs/` and is cited from the report                                                                                                                                                                                                                                                                                                  |
| O3a | Report in **Google Docs**       | Iteration 4 writes the report in a Google Doc (Drive connector, `google-workspace` skill). Figures are exported as PNG from `results/final/` and inserted; numbers are pasted from `numbers.json`, and a script compares the doc text exported as plain text against the registry. Page count is checked on the PDF export, set to two columns if the course template requires it (to confirm at G0). Final PDF is saved into the repo |
| O3b | Slides as **.pptx**             | Iteration 6 builds a `.pptx` (pptx skill), saved in `presentation/`; a PDF copy is the backup                                                                                                                                                                                                                                                                                                                                          |
| O1  | User validation **not run yet** | This is the largest schedule change. US 9.2 moves into this sprint as **iteration 3**, with sessions held Nov 18-21 so the summary exists before the Nov 22 freeze. The protocol is already written in `docs/sprint9_plan.md` iteration 5. Open items below: app freeze status and recruits                                                                                                                                            |

## 1c. New course requirements received 2026-11-17 14:03 (final video, code and peer review)

These **replace the in-person presentation assumptions** in earlier drafts and move the main deadline from Dec 14 to **Wed Dec 9, 11:59 pm**.

| requirement                                                                                                                                                                                                | consequence                                                                                                                                                |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One post by **Wed Dec 9**: YouTube link (10-15 min, unlisted is fine, must open in a private window), slides (PDF or PPTX), code as one `.zip` with a README, 2-3 sentences describing the project         | Everything below is built backwards from Dec 9. My internal target is **posted by Tue Dec 8, 6 pm**, so a broken link or a zip problem has a day to absorb |
| **Visual demo is required** (15 pts; zero if missing): the system running on real inputs, real outputs, showing the main finding. Scrolling code or static screenshots do not count                        | The Sprint 9 app is the demo, but it must be shown **doing something that demonstrates the finding** (section 3, iteration 6), not just working            |
| Story **one-third to one-half qualitative** (20 pts), the rest technical (30 pts): data, model and why, training and evaluation with a baseline, quantitative results, what worked and did not, next steps | Talk structure in iteration 6 is rebuilt to this split. Failures must be shown, not just mentioned                                                         |
| Code (10 pts): zip with a README that says how to run it; **no large datasets or model weights, link to them instead**                                                                                     | New work item: `scripts/make_submission_zip.sh`, size check, weights and data links (this makes open item O4 mandatory)                                    |
| Peer reviews by **Sat Dec 12, 11:59 pm** (10 pts): three classmates, each reply has one thing done well, one technical question or suggestion, one clarity suggestion                                      | Time is reserved on Dec 10-12 (about 45 minutes per review including watching the video)                                                                   |
| Grading: complete submission 10, demo 15, qualitative story 20, technical approach 30, code 10, presentation quality 5, peer reviews 10                                                                    | Section 2 is re-mapped to these weights                                                                                                                    |

**Answered (O6, 2026-11-17 14:07):** there is **no written report** in the course requirements and the in-person talk is gone. The Track 2 report items (3-4 pages, Google Doc, 8-12 citations) are dropped. What survives from them: the verified related-work check (one slide plus the README), the casebook, and the number-integrity machinery, because they feed the video and the README. The old Dec 14 deadline no longer exists. Also answered: the zip has no size limit (keep it small anyway), and the weights go on **Hugging Face or Drive**.

**Note on rubric weight:** the new grading has no line for user validation. It is now optional supporting evidence, not a graded deliverable, which changes how much risk it deserves (see iteration 3).

## 2. What the rubric rewards, and where this sprint earns it

**Weights from the new assignment (100 points):** technical approach 30, qualitative story 20, demo 15, complete submission 10, code 10, peer reviews 10, presentation quality 5. The older Track 2 table below is **superseded**: its report and in-person presentation rows no longer apply. It is kept only because its repository rows (code quality, reproducibility, testing, research standards) still describe good work for the new 10-point code criterion and the README.

| rubric item                           | pts | what is needed                                                                            | owner     |
| ------------------------------------- | --- | ----------------------------------------------------------------------------------------- | --------- |
| Code quality and architecture         | 4   | Clean modules, docstrings, no dead scripts                                                | Iter 5    |
| System design                         | 1   | One architecture diagram (training pipeline and serving)                                  | Iter 5    |
| Testing and validation                | 1   | Full suite green, tests for the new final-report code, parity and API tests already exist | Iter 1, 5 |
| Reproducibility and documentation     | 4   | README rewrite, `docs/methodology.md`, claim-to-command map, pinned env, fresh-clone test | Iter 5    |
| Research standards                    | 4   | Data ethics statement, model card, honest limits, tidy repo                               | Iter 5    |
| Research quality (novel contribution) | 4   | Contribution stated plainly (section 3)                                                   | Iter 4    |
| Technical rigor                       | 1   | Pre-declared rules, speaker-level bootstrap, Holm for the headline family                 | Iter 1, 4 |
| Literature integration                | 1   | 8-12 verified citations and a positioned related-work paragraph                           | Iter 4    |
| Experimental methodology              | 3   | Ablation chain B to F to FT to MT, subgroup analysis, significance tests                  | Iter 1    |
| Results analysis                      | 1.5 | Final figures and tables, interpretation, weakness casebook                               | Iter 1, 2 |
| Academic communication                | 3.5 | Conference-format report with captions                                                    | Iter 4    |
| Presentation (8 pts across 7 items)   | 8   | 8-10 min talk, demo, rehearsal, Q&A bank                                                  | Iter 6, 7 |

**Contribution statement (draft, to be tested against the evidence in iteration 4).** The rubric asks for a novel contribution. This project does not claim a new accuracy record. What it can defend:

1. A single-encoder multi-task model that matches seven single-task models on seven heads at one seventh of the encoder cost, with the negative transfer on mispronunciation detection diagnosed (gradient shares) and repaired (GradNorm).
2. A pre-declared, speaker-grouped protocol for finding and testing fixes, including a reported negative result (child/teen mispronunciation) and a correction of an earlier diagnosis (US 8.3, section 5).
3. An end-to-end local demo with the alignment sensitivity measured and disclosed in the interface.

## 3. Iteration plan

Each iteration ends with something that exists and a gate. If a gate fails, the fallback is named in advance.

### Iteration 0: audit, commit and decisions (Tue Nov 17, about half a day)

- Commit the untracked Sprint 9 files and the `audio.py` change after reading the diff. Run the full `pytest tests` once on the Mac and record the result (baseline for iteration 5).
- Get the open items in section 6 answered.
- Check that everything the final package needs exists **locally**: `results/analysis/us71/*.npz` (including the `S8-*` bundles), the `results/tables/**` CSVs, and the serving checkpoint. List what exists only on the lab and copy it now (T5).
- Build the **inventory of every number and figure the report and slides can contain** (`docs/us101_inventory.md`): source file, column, precision, which system. This is the same step that made US 7.1 reliable.
- **Gate G0:** clean `git status`; open items answered or defaulted in writing; inventory complete; lab-only files listed with a copy date.

### Iteration 1: US 10.1a, final tables and figures (Wed-Thu Nov 18-19)

Deliverable: `python -m src.evaluation.report_final` (new, thin) writing `results/final/` (CSV tables, PNG and PDF figures, `numbers.json`). It **reads** saved tables and bundles; it recomputes nothing that a sprint already stored, except where a figure needs the paired intervals that `report_us71_pairs` already produces.

- Tables (each with a caption written next to the CSV):
    - T1 systems ladder B, F, FT, MT-GN15 on 9 tasks, with intervals (from `us71_systems.csv`).
        - T2 paired comparisons with significance verdicts, **Holm-adjusted for the headline family** (the primary contrast per research question). The family is declared in the inventory before generating the table; the unadjusted verdicts stay in the appendix. This closes the "no multiple-comparison correction" limit from the midterm report as far as the evidence allows.
        - T3 single-task vs multi-task (FT-base, MT-full, MT-GN15, MT-regroup) with the GradNorm disclosure.
        - T4 generalization by L1 and age group (from `us81_*.csv`), and the ablation chain (`us82_ablation*.csv`).
        - T5 the weakness-to-fix ledger (iteration 2 owns its text).
        - T6 serving: parity, latency, alignment sensitivity (`results/tables/serving/`).
- Figures (one script function each, shared style from the `dataviz` skill, readable in grayscale, captions state n and interval type):
  F1 results ladder with intervals; F2 forest plot of paired deltas; F3 single vs multi-task per head with GradNorm; F4 child/teen vs adult gap and per-L1 results; F5 ablation chain; F6 before/after for each weakness case; F7 gradient shares (existing `us62` figure, restyled); F8 system diagram; F9 app screenshot.
- **Number integrity:** `numbers.json` stores each reported number with its source file and column. A test (`tests/test_report_final.py`) recomputes it from the source and asserts equality to the stated precision. The report and slides take numbers only from this file.
- **Gate G1:** the command regenerates everything from a clean `results/final/`; the test passes; every figure in the inventory exists; no number differs from its sprint table at 3 decimals.

### Iteration 2: US 10.1b, the weakness-to-fix casebook (Thu-Fri Nov 19-20)

Deliverable: `docs/weakness_fix_casebook.md`, one section that the reviewer asked for. Every case uses one template: symptom; how it was measured; diagnosis; fix tried and why it was chosen; before/after with interval; outcome class; what remains.

| case                                                    | sprint | outcome class                                                  |
| ------------------------------------------------------- | ------ | -------------------------------------------------------------- |
| Class imbalance (baseline predicts no errors)           | 3      | fixed for detection, precision still low                       |
| Missing prosody cues                                    | 3      | fixed                                                          |
| Wrong encoder layer (wav2vec 2.0)                       | 4      | fixed                                                          |
| Over-confident heads, unstable seed, hidden overfitting | 5      | stability fixed; test did not improve on sentence tasks        |
| Negative transfer onto mispronunciation (-0.026 F1)     | 6      | fixed by GradNorm (with the adoption-rule disclosure)          |
| Child/teen mispronunciation gap                         | 8      | **negative result**; diagnosis corrected by the threshold test |
| Low-score compression (W8)                              | 3-5    | open, documented, handled in the app wording                   |
| Alignment sensitivity of word and phone feedback        | 9      | measured, disclosed in the interface                           |

- Each outcome is classed (fixed, partly fixed, negative, open) with one sentence on the pattern the midterm report already named: fixes worked where the cause was a rule, a layer or a loss balance, and not where the cause is the data.
- Pick the **three cases that go into the report body** (proposal: 5, 6 and 8, because they cover instability, a repaired transfer problem and an honest negative). The rest go to the appendix and the slide Q&A bank.
- **Gate G2:** every case has all template fields; every number in it resolves to a `numbers.json` key; the table above has no case without an outcome class.

### Iteration 3 (revised 2026-11-23): US 9.2 without participants, plus the results freeze

**Dates in the iteration headings below are superseded by the calendar in section 4.** The decision rule further down is no longer needed: the answer is Package B, items 1 and 2, with nobody recruited.

**US 9.2 is replaced by two real-input checks.** Neither is a user study and neither is called one. The document is `docs/us92_no_participants.md`, which states the deviation from the roadmap in its first line.

**Check 1: held-out real learner speech (replay).**

- **Inputs:** real recordings from SpeechOcean762 **test speakers**, who were never in training, each with expert scores. The bank already has 7 prompts whose source utterances are from test speakers. Use the matching recordings, plus other test-speaker recordings of the same sentences if the corpus has them.
- **Selection rule, written down before anything is run:** about 12 recordings chosen by a fixed pattern (evenly spaced over the sorted utterance ids of the eligible test recordings, as `parity.py` did), not by looking at how well the model does. The one known alignment failure (`096490020`) is **added as a labelled failure example**, outside the sample, and never counted in the table.
- **How it runs:** each recording goes through the **real backend** (`POST /assess` with its `prompt_id`), exactly as the app does. For the video, the front end gets a small **"Upload a recording"** button that feeds a wav into the same pipeline, so the app is seen scoring held-out learners. The expert scores are shown next to the model scores in a table (script output or slide), not inside the app.
- **Output:** `results/tables/serving/heldout_replay.csv` with expert sentence scores, the model's four sentence scores, word accuracy, phone flags, and alignment warnings; descriptive agreement only (n is about 12, so no significance claims). Also report agreement with the saved offline predictions as a parity check.
- **What it shows:** the live app on real accented speech with ground truth, including where it disagrees. **What it does not show:** anything about how learners experience the feedback.

**Check 2: planted errors by you (sensitivity test).**

- **Design:** about 6 predeclared substitutions in words that are in the prompt bank, for example "this" read as "dis" (DH to D, p01), "very" as "wery" (V to W, p02), "think" as "sink" (TH to S, p13), "three" as "tree" (TH to T, p16). Final list fixed before recording, in `docs/us92_no_participants.md`.
- **Procedure:** for each prompt, record the **normal read three times** and the **planted read three times**, on the same day with the same microphone, in randomized order. Send everything through the live app.
- **Measures:** the target word's accuracy score and whether the target phone is flagged, planted against normal; the same measures for the **other** words in the sentence (controls, should not move); sentence scores for context.
- **Reported as:** per-prompt differences with all 3+3 values shown (no averages hiding spread), and the count of planted errors flagged versus normal reads flagged (false alarm count). Say on camera that this is **one speaker simulating errors**, and that it tests whether the feedback responds, not whether it is accurate on real learners.
- **Honest limits to state:** one speaker, imitated errors are cleaner than real ones, no blinding, the model never saw this speaker or microphone.

**Optional (cut first if the schedule is tight):** a synthetic-voice stress clip as described in the answer to the AI-voices question below.

**Results freeze (moved):** tag `results-freeze-v1` on **Sun Nov 29**, after the independent numbers audit of `results/final/`, the casebook and the Package B tables.

(The following paragraphs are the earlier plan for participants, kept for the record.)

- **Start today (Nov 17), because everything else waits on people's calendars:** send recruiting messages for about 5 peers, at least 2 non-native English speakers, 15-minute sessions on Nov 18-21. Fewer than 5 is acceptable and reported honestly.
- **Pre-conditions (check in iteration 0):** Sprint 9 iteration 4 (feedback wording, the "estimates only" note, "might need practice" language) and the end-to-end pass on the Mac must work, and the app is frozen at v0.9 **before the first session** so every participant sees the same version. If either is missing, finishing it is the first task of this sprint (Nov 17-18).
- Run the protocol in `docs/sprint9_plan.md` iteration 5 unchanged (4 prompts, one planted-error probe, three 5-point ratings, one comprehension check, three open questions, verbal consent, no audio kept, anonymous IDs P1-P5).
- Write `docs/us92_validation.md` by Sat Nov 21. It states what it does not show (not an accuracy test, small n, possibly native speakers).
- **Decision rule, applied on Fri Nov 20 evening (what to do if recruiting falls short).** The new grading has no line for user validation, so this is optional evidence and should never cost the demo:

| sessions completed | what the summary says                                                  |
| ------------------ | ---------------------------------------------------------------------- |
| 3 or more          | Qualitative validation summary as planned, n stated                    |
| 1-2                | Reported as a **pilot**, n stated in the first line, no generalisation |
| 0                  | Package B below, and the video says plainly that no user study was run |

- **Package B (no participants), all real inputs and honestly labelled:**
    1. **Held-out real learner speech:** run 10-15 test-set utterances from SpeechOcean762 (real non-native speakers the model never trained on, with expert scores) through the app and show model vs expert scores. This is not a user study, but it is real accented speech with ground truth and is strong demo material.
    2. **Self-test with planted errors:** you read prompts correctly and with deliberate substitutions (for example "th" as "s" or "d", "v" as "w"). Say on camera that this is you simulating errors, not a learner.
    3. **Heuristic walkthrough:** you and one classmate or friend (any native language) go through the interface and note what is confusing. Needs 15 minutes, not a study.
    4. **Async check (if two or three people say yes to something smaller):** send a 3-minute recorded walkthrough and four questions (what did the colours mean, what would you practise next, did anything look wrong), which tests whether the feedback screens are understandable without a session.
    5. Where to ask: course discussion board and classmates, CAiMLL colleagues, friends or family who learned English as a second language, a campus international-student or language-exchange group.

**On AI-generated accented speakers (your question).** Synthetic voices can be used, with limits:

- **They cannot replace user validation.** Validation measures whether a _person_ finds the feedback clear, useful and trustworthy. A generated voice cannot rate anything, so the clarity, usefulness and trust results would simply be empty.
- **They are not evidence of generalization.** A text-to-speech voice with an "accent" is a clean, regular imitation of how a native-accent voice sounds. It is not a learner's inconsistent errors, disfluencies or pauses, and the model was trained on real L2 speech. A score on such audio tells us how the model reacts to unusual audio, not how it treats real learners, and there is no ground-truth label to compare it to.
- **What they are good for:** a labelled **stress test** only. Example: synthesize the same sentence once correctly and once with a known phone swapped (by respelling the word), run both through the app, and show whether the flagged word moves. That is a controlled sensitivity check with a known manipulation, and it can be a short extra clip in the demo, clearly captioned "synthetic audio, not a real learner". Expect odd behaviour because the audio is out of distribution, and report that rather than hiding it.
- **Do not** clone a real person's voice, present synthetic speakers as participants, or mix synthetic results into any table of human data. Check the terms of whichever tool you use.
  Recommended order if recruiting fails: Package B items 1-3 first (all real), then the synthetic stress test as a bonus clip if time remains.
- **Independent numbers audit** of `results/final/` and the casebook by a reader who has not seen how they were built (a separate review pass against the source tables), because these numbers will be copied into the report and slides.
- Fix what the audit finds, then tag `results-freeze-v1` on Sun Nov 22 and write the date into `docs/us101_inventory.md`.
- **Gate G3:** tag exists; audit findings closed or listed as limits; errata log started (empty is fine).

### Iteration 4: video script, slide skeleton and demo trials (Mon Nov 23 - Sun Nov 29)

The written report is gone (O6), so this iteration is the start of the video, using the time the report would have taken.

- Write the **script** segment by segment against the iteration 6 timing table, taking every number from `numbers.json`. Build the `.pptx` skeleton with all figure slots filled from `results/final/`.
- **Related work check:** verify the handful of sources the video names (SpeechOcean762, L2-ARCTIC, GOPT, wav2vec 2.0, WavLM, Montreal Forced Aligner, GradNorm) online before naming them on a slide or in the README. I will not cite from memory.
- **Demo trials:** run Demo A and B end to end on the Mac at least twice (see iteration 6) so the Dec 4 recording is not the first attempt.
- **Gate G4:** script complete; slide skeleton complete with real figures; the demo works twice in a row; sources verified.

### Iteration 5: US 10.2a, repository and reproducibility (parallel, Nov 23-29; code freeze Sun Nov 29)

- **README rewrite:** purpose, results table (all nine tasks), repo map, install (pip and conda), the three-step quick path (tests, regenerate final tables, run the demo), data access and licensing, hardware notes, project status finished.
- **`docs/methodology.md`** (the README already points to it): data, splits, features, models, training recipe, loss balancing, evaluation and statistics, pre-declared rules, what was selected on validation.
- **`docs/REPRODUCE.md`:** a table from each reported claim to the command, inputs and expected output; which runs need a GPU (lab scripts) and which run from saved predictions on a laptop. Checkpoints are git-ignored, so state exactly how to obtain the serving checkpoint (decision O4).
- **Model card and data ethics** (`docs/model_card.md`): intended use, not a grade, subgroup gaps with intervals, alignment sensitivity, SpeechOcean762 and L2-ARCTIC licence terms, no audio retained by the app.
- **Environment:** compare `requirements.txt` and `environment.yml` pins; add the Sprint 9 packages to the conda file; document the MFA environment.
- **Tests:** run the whole suite; add `test_report_final.py`; list what is not covered. Do not chase coverage numbers.
- **Tidy:** move or ignore `s8_*.out`, `dist/`, `other/`, `wandb/`; remove dead scripts or label them; check no large files or secrets are committed.
- **Freeze the demo:** tag `demo-v1.0` after a last backend and front-end test run; note the exact commit in the README.
- **Gate G5 (fresh clone):** on the Mac, clone into an empty folder, follow only the README, run `pytest`, regenerate `results/final/`, and start the demo. Every failure becomes a README fix. I cannot run this myself (my shell is a Linux VM, not your Mac), so it is a checklist you run and report back.

### Iteration 6: demo, slides and video script (Mon Nov 30 - Thu Dec 3; slide skeleton may start Nov 27)

**Talk structure, target 13 minutes (limit 10-15), about 45% qualitative.** Figures come from `results/final/` only.

| #   | segment                                                                                                                                                                      | min  | part               |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | ------------------ |
| 1   | The problem: ESL learners get no detailed, immediate feedback; who would use this                                                                                            | 1:00 | qualitative        |
| 2   | **Demo A (live recording, real microphone):** read a sentence normally, then read it again with one deliberate mispronunciation; the word and phone feedback visibly changes | 2:00 | qualitative + demo |
| 3   | Real examples and **where it fails:** a clip where alignment shifts and word feedback becomes unreliable; child/teen speakers; low scores compressed toward the mean         | 1:30 | qualitative        |
| 4   | Results in plain words (what the numbers mean for a learner, including the negative result)                                                                                  | 1:00 | qualitative        |
| 5   | Data and protocol: SpeechOcean762 and L2-ARCTIC, sizes, speaker-independent splits                                                                                           | 1:00 | technical          |
| 6   | Method and why: baseline, frozen WavLM, fine-tuned, multi-task with GradNorm; one encoder for seven heads                                                                    | 1:30 | technical          |
| 7   | Training and evaluation: metrics, speaker-level bootstrap, baseline comparison                                                                                               | 0:45 | technical          |
| 8   | Quantitative results: ladder chart, multi-task parity, subgroup gap                                                                                                          | 2:00 | technical          |
| 9   | Weakness to fix: the negative result (US 8.3) told in full, plus one fixed case (GradNorm)                                                                                   | 1:15 | technical          |
| 10  | What worked, what did not, next steps, and **what I learned**                                                                                                                | 0:45 | both               |

That is about 5:30 qualitative (42%), 7:30 technical, and leaves two minutes of margin on each side of the 10-15 limit. Slides are about 12, with the demo segment shown as screen recording.

**Demo design (the 15-point item).** It must run the real system on real inputs and show the main finding. Plan:

1. **Demo A** as in segment 2, recorded live on the Mac with the on-screen microphone indicator visible and the unedited score screens. The planted-error probe is the proof that the feedback responds to what was said.
2. **Demo B (failure case):** the same app on a clip where word alignment is off, to show the limit the interface warns about.
3. **Demo C (stretch, decide at G0): baseline vs model side by side** on the same 3 utterances (MFCC baseline against MT-GN15). This needs saved baseline fits and an inference-only script; no retraining. If the baseline model was never persisted, drop this and keep A and B. Do not build it if it threatens the Dec 4 recording date.
4. Practice the demo until it works twice in a row, then record it in separate takes so a stumble means re-recording one clip. Use only your own voice or a volunteer's **with their consent**; never show data from the validation sessions.

## Other work in this iteration

- Slides as `.pptx` in `presentation/final/` plus a PDF copy; speaker notes with the script and timestamps.
- **Submission zip:** `scripts/make_submission_zip.sh` builds one zip of code, docs, configs, tests, the app (without `node_modules`) and small result tables, excluding `data/`, `results/models/`, `wandb/`, `dist/`, logs and caches. The script prints the size and fails above a limit I will set with you (suggest 50 MB). The README inside says how to run (a) the tests, (b) regenerating the final tables from the included tables, (c) the demo, with **links** to the model weights and datasets.
- **Q&A bank** (`docs/qa_prep.md`) is demoted to optional: useful for the report discussion and for answering peer comments, but no live Q&A now.
- **Gate G6:** slides and script complete Thu Dec 3; demo runs twice in a row; zip builds and the README works when unzipped into an empty folder on the Mac.

### Iteration 7: record, upload, post, review (Fri Dec 4 - Sat Dec 12)

- **Fri Dec 4 - Sat Dec 5:** record the video in segments (screen recording plus voice, 1080p). One timed full run-through first; cut slides rather than speed up. Demo takes recorded separately.
- **Sun Dec 6:** edit. Check the total is 10-15 minutes (target 13) and that the audio is clear.
- **Mon Dec 7:** independent **audit of the slides and script** against `numbers.json` and the casebook, then fix. Upload to YouTube as **unlisted**.
- **Tue Dec 8:** open the link in a private browser window; confirm duration, audio and that the demo is legible at normal size. Build the final zip and check that it unzips and runs from the README. Write the 2-3 sentence project description. **Post by 6 pm** (Dec 9 11:59 pm is the real deadline).
- **Wed Dec 9:** buffer only. Nothing new.
- **Thu Dec 10 - Sat Dec 12:** three peer reviews (watch, then one thing done well, one technical question or suggestion, one clarity suggestion; specific and kind). Do them by Fri Dec 11.
- **Dec 11:** copy checkpoints, predictions and tables off the lab (it ends Dec 12). Tag `final-v1.0`.
- **Gate G7:** link verified in a private window; slides and zip attached; post made; three peer reviews submitted.

After Dec 12 nothing is due. Any remaining repo polish can happen then, but the post made on Dec 8-9 is the submission.

## 4. Calendar

| date                                                                                                                        | focus | exit |
| --------------------------------------------------------------------------------------------------------------------------- | ----- | ---- |
| **Rewritten on Mon Nov 23.** The Nov 17-22 block did not happen in the repo, so everything shifts and the freeze is Nov 29. |

| date                      | focus                                                                                                                                                                                                                       | exit   |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| Mon Nov 23 (tonight)      | Answer the open questions; commit the plan                                                                                                                                                                                  |        |
| Tue Nov 24                | Iteration 0 (run `pytest`, tag the demo build, number inventory); start iteration 1                                                                                                                                         | G0     |
| Wed Nov 25                | Iteration 1: `report_final`, `numbers.json`, figures; write the Check 1 and Check 2 selection rules into `docs/us92_no_participants.md` **before** running anything                                                         | G1     |
| Thu Nov 26 (Thanksgiving) | Light day: casebook draft only                                                                                                                                                                                              |        |
| Fri Nov 27                | Iteration 2: finish the casebook; run Check 1 (replay) through the backend                                                                                                                                                  | G2     |
| Sat-Sun Nov 28-29         | Record Check 2 (planted errors); analyse both checks; independent numbers audit; **results freeze, tag `results-freeze-v1` Sun Nov 29**                                                                                     | G3     |
| Mon Nov 30 - Wed Dec 2    | Iteration 5: README, `methodology.md`, `REPRODUCE.md`, model card, weights upload (Hugging Face or Drive), "Upload a recording" button, submission zip script, demo tag. Iteration 4: script and slide skeleton in parallel | G4, G5 |
| Thu Dec 3                 | Iteration 6: slides final; demo trials twice in a row; zip built and unzipped in an empty folder                                                                                                                            | G6     |
| Fri-Sat Dec 4-5           | Iteration 7: record the video in segments                                                                                                                                                                                   |        |
| Sun Dec 6                 | Edit; check 10-15 minutes                                                                                                                                                                                                   |        |
| Mon Dec 7                 | Independent audit of slides and script; upload to YouTube unlisted                                                                                                                                                          |        |
| Tue Dec 8                 | Verify the link in a private window; final zip; **post by 6 pm**                                                                                                                                                            | G7     |
| **Wed Dec 9**             | **Deadline 11:59 pm** (buffer day)                                                                                                                                                                                          |        |
| Dec 10-12                 | Three peer reviews (deadline Sat Dec 12, 11:59 pm); lab copy-off Dec 11                                                                                                                                                     |        |

Slack: with no report, the deadline moving to Dec 9 is manageable. If something slips, it is spent in this order: video quality, repo polish. It is never spent on new model work. If the schedule gets tight, the first cuts are Demo C, the synthetic stress-test clip, the optional Q&A bank and the extra casebook cases, not the demo itself.

## 5. Submission checklist (from the rubric, to be ticked in iteration 7)

Repository: clear structure, README that says how to run, tested code, reproducibility notes, portfolio-ready organization. Course post (new, due Dec 9): working unlisted YouTube link of 10-15 minutes with a real visual demo, slides (PDF or PPTX), one code zip with a README and no large data or weights, 2-3 sentence description; three peer reviews by Dec 12. The older Track 2 report and in-person talk no longer apply. Research standards: contribution stated, controls and significance tests present, ethics addressed (data licences, no audio retained), limits reported.

## 6. Risks

| risk                                                                | likelihood | mitigation                                                                                                      |
| ------------------------------------------------------------------- | ---------- | --------------------------------------------------------------------------------------------------------------- |
| 13 minutes is not enough for all the material                       | high       | Triage in iteration 2 (two weakness cases in full, the rest in the README and the casebook)                     |
| A number on a slide disagrees with a table                          | medium     | `numbers.json` with a recompute test; the Dec 7 audit                                                           |
| No participants for user validation                                 | certain    | Two real-input checks instead (replay of held-out learner speech, planted errors); never called a user study    |
| The Nov 17-22 work did not happen, so the schedule is 6 days behind | certain    | Freeze moved to Nov 29; casebook and Check 1 on Nov 25-27; cut list in section 4                                |
| Lab access ends before a needed file is copied                      | medium     | Inventory in iteration 0; final copy by Dec 11                                                                  |
| Fresh clone fails on a missing step (MFA, ffmpeg, checkpoint)       | medium     | G5 on the Mac; document the checkpoint route                                                                    |
| Planted-error check is one speaker and imitated errors              | high       | Say so on camera and in `docs/us92_no_participants.md`; report all 3+3 values; claim sensitivity only           |
| The "novel contribution" criterion is hard for a comparative study  | medium     | Section 2 framing; negative results and the corrected diagnosis are the evidence of rigor                       |
| Time lost to other courses or work in the Nov 23-Dec 13 stretch     | unknown    | Freeze dates; slack ordered in section 4                                                                        |
| Demo is judged "not a real demo" (0 of 15 points)                   | low        | Real microphone, unedited score screens, planted-error probe, a failure case; no static screenshots as the demo |
| Video outside 10-15 minutes, bad audio or a link that does not open | medium     | Target 13 minutes, verify in a private window on Dec 8, post a day early                                        |
| Zip too large or missing weights links                              | medium     | Exclusion script with a size gate, links for weights and data, unzip test on Dec 8                              |
| Early deadline leaves little slack after the late start             | high       | Cut list in section 4; Thanksgiving is a light day; post a day early                                            |

## 7. Open items (answers change the plan)

Answered: O1 (validation not run), O2 and O3 (report format, now void because there is no report), O4 (weights on Hugging Face or Drive), O5 (video due Dec 9), O6 (no report, no in-person talk), O7 (no zip size limit). Presentation slides are `.pptx`.
Still open:

- **O1b.** Done on Nov 23: one full record-to-results pass works in a real browser (Chrome). The VS Code embedded browser has limited audio playback support, so demo and recording happen in Chrome. Tag `demo-v1.0` after iteration 0.
- **O1c.** Void: no participants will be recruited (Package B, section 3, iteration 3).
- **O4b.** Hugging Face or Drive: pick one when iteration 5 starts. Check the dataset licence terms before publishing weights; the served model was trained on SpeechOcean762 only, but I have not verified its licence, so the choice of public or private hosting follows what `data/README.md` says.
- **O8.** Are there saved fits of the MFCC baseline (needed only for the optional side-by-side Demo C)? I will check in iteration 0.
