# US 9.2 without participants: two real-input checks

**Deviation from the roadmap, stated first:** US 9.2 was a user validation with recruited participants. No participants were recruited. It is replaced by two checks on real inputs. **Neither is a user study, and neither says anything about how learners experience the feedback.** The course grading has no line for user validation, so these are supporting evidence for the demo.

Written 2026-11-27, **before any recording was scored**. The rules below are fixed by committing this file; changing them afterwards is a logged deviation in section 4.

## 1. Check 1: held-out real learner speech (replay)

**Question.** Does the running app, on real accented speech from speakers the model never saw, give scores that agree with expert scores, and where does it disagree?

**What it is not.** It is not a test of accuracy with significance (n is about 12 recordings), and it says nothing about browser-microphone audio: the recordings are the corpus WAVs.

### 1.1 Input and selection rule (fixed before running)

1. **Eligible recordings:** SpeechOcean762 utterances in the official **test** split (125 speakers, never used for training or selection), with alignment status `ok`, and a duration within the app's own limits (0.8 s to 20 s).
2. **Sample:** sort the eligible utterance ids as strings; take **12** positions `numpy.linspace(0, N-1, 12).astype(int)` (the pattern `src/serving/parity.py` uses). No look at any model output, any expert score or any recording before the list is written. No re-draws and no replacements: if the app returns an error for a recording, the error is the result for that row.
3. **Order of running:** ascending utterance id.
4. **Failure example (outside the sample, never counted):** utterance `096490020`, the clip where the live alignment is shifted by 0.6 to 1.0 s. It is a **training-split utterance** (speaker 9649, adult), so it is not held-out speech and is labelled that way wherever it is shown. It is run once, reported in its own rows, and used only to show the alignment limit (Demo B).
5. **How it runs:** each WAV is sent to the real backend `POST /assess` through the application object (same request parsing, audio preparation, forced alignment, model and response as the app), with a prompt bank built from the selected sentences (the app's own bank holds only 16 prompts). Alignment and model are the production ones (`mfa align_one`, `MT-GN15` seed 0).

### 1.2 Measures (fixed before running; descriptive only)

| level                                   | measure                                                                                                                                                |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| sentence (4 scores, 12 recordings)      | model score and expert score side by side; mean absolute error; Pearson r (reported with n, no p-value)                                                |
| word (all words in the 12 recordings)   | mean absolute error and Pearson r of model word accuracy against the expert word accuracy                                                              |
| phone (all phones in the 12 recordings) | phones the experts scored below 1 (the `phone_mispron_t1.0` definition) against phones the app flags: true positives, false positives, false negatives |
| robustness                              | any app error, any alignment warning, duration, timings                                                                                                |

Also reported: the speaker and age group of each recording, so a reader can see the sample is not a subgroup study.

### 1.3 Outputs

- `results/tables/serving/heldout_selection.csv`: the 12 chosen recordings with expert labels, written by the `select` step **before** the model is run.
- `serving/work_replay/prompts.json`: the prompt bank built from those recordings.
- `results/tables/serving/heldout_replay.csv`, `heldout_replay_words.csv`, `heldout_replay_summary.csv`: the scored rows, written by the `run` step.

### 1.4 What it shows and does not show

Shows: the live system on real accented speech with ground truth, including where it disagrees with the experts. Does not show: significance, generalisation, accuracy on child/teen speakers specifically, microphone and room effects, or how learners experience the feedback.

## 2. Check 2: planted errors (sensitivity test)

**Frozen by commit before the first recording.** Code: `src/serving/planted_check.py`.

**Question.** When the author deliberately mispronounces one word, does the feedback on that word, and only that word, respond?

### 2.1 Design (fixed before recording)

Six substitutions, each in a word of the app's own prompt bank (no new prompts), one different sound change each:

| id | prompt | sentence | word | planted read | phone replaced |
|---|---|---|---|---|---|
| s1 | p01 | She is out of this world. | this | "dis" | DH to D |
| s2 | p02 | The house was very still. | very | "wery" | V to W |
| s3 | p13 | What do you think we should do with it. | think | "sink" | TH to S |
| s4 | p16 | Three travelers found a strange purple treasure yesterday. | three | "tree" | TH to T |
| s5 | p03 | We want to play a little game. | little | "leetle" | IH to IY |
| s6 | p05 | There is just so much work to do. | much | "mush" | CH to SH |

- **Reads:** per substitution 3 normal reads and 3 planted reads (36 in total), same day, same microphone, same room, same speaking rate as far as possible.
- **Order:** one fixed random order, seed 0, written by `python -m src.serving.planted_check sheet` to `results/tables/serving/planted_sheet.csv` (`r01` to `r36`). Record in that order, one file per row, named `r01`, `r02`, and so on. The planted read must be only the one change; the rest of the sentence is read normally.
- **Scoring:** `python -m src.serving.planted_check run --dir <folder>` sends each file through `POST /assess` with the app's production prompt bank, alignment and model. No file is re-recorded after it has been scored, except for a technical fault (silence, a cough, a clipped file), which is logged in section 4 with the reason.

### 2.2 Measures (fixed before recording; descriptive only)

- **Target word:** the model's word accuracy, and whether the replaced phone is flagged, for each of the 3 normal and 3 planted reads. All 6 values per substitution are shown, not averages alone.
- **Controls:** the mean accuracy of the other words in the sentence and the number of phones flagged in them, normal against planted. They should not move.
- **Counts:** planted target phones flagged out of 18, against normal target phones flagged out of 18 (the false-alarm rate).
- **Reading the result:** the check passes for a substitution only if the planted reads score lower than the normal reads on the target word in all three pairs or the target phone is flagged more often. A substitution where the feedback does not move is reported as such; nothing is dropped.

### 2.3 Limits (to be said on camera)

One speaker simulating errors, imitated errors are cleaner and more regular than real ones, no blinding (the author knows which read is which), the model never saw this speaker or microphone, and the app's word and phone feedback is already known to be approximate (casebook cases 7 and 8). This tests whether the feedback responds to a known change, not whether it is accurate on real learners.

## 3. Results

### 3.1 Check 1: held-out replay (12 recordings, run 2026-11-27 after the fix in section 4)

Files: `results/tables/serving/heldout_replay.csv`, `heldout_replay_words.csv`, `heldout_replay_summary.csv`. All 12 recordings returned a result (no app errors, no alignment warnings); each took about 3.3 to 3.6 s to align. The sample has 5 child/teen and 7 adult speakers, all different. **n is 12: everything below is descriptive, with no significance claim.**

| level | measure | value |
|---|---|---|
| sentence accuracy | mean absolute error, Pearson r | 0.63, 0.91 |
| sentence fluency | mean absolute error, Pearson r | 0.86, 0.66 |
| sentence prosodic | mean absolute error, Pearson r | 0.89, 0.75 |
| sentence total | mean absolute error, Pearson r | 0.72, 0.87 |
| word accuracy (82 words) | mean absolute error, Pearson r | 0.72, 0.55 |
| phones (240) | expert scored below 1 / app flagged | 13 / 5 |
| phone flags | true positive / false positive / false negative | 2 / 3 / 11 |

What the rows show:

- **Sentence scores track the experts, especially accuracy and total.** The two lowest expert totals (3 and 5) are also the two lowest model totals (5.71 and 4.70), but the model put the clip the experts scored 3 at 5.71, an overestimate of 2.7, the largest sentence error in the sample. Its fluency score for that clip is 6.5 against an expert 3.
- **Word and phone feedback is weaker than the sentence scores.** Every one of the nine words the experts scored below 7 got a model score of at least 6.1 (range 6.1 to 10), for example a word the experts gave 3 that the model scored 10. This is the low-score compression of casebook case 7, seen on real held-out speech.
- **Flags are rare and mostly absent where nothing is wrong.** In the 10 recordings with at most one expert-scored error, the app flagged no phone. All 5 flags fell in the two weakest recordings, which hold 12 of the 13 expert-scored errors; 2 of the 5 flags match an expert-scored error and 3 do not. 11 of the 13 expert-scored errors were not flagged.

What it does not show: significance, any subgroup result (5 child/teen recordings), anything about browser-microphone audio, or how learners experience the feedback.

### 3.2 Failure example (training-split utterance `096490020`, not held-out speech)

Run 2026-11-27, reported separately and never in the table above. The app returned a normal result: HTTP 200, **no warning**, sentence total 5.48 against an expert 4. Word feedback is wrong without any signal: "it's", "not" and "now" were scored 9.2, 9.9 and 8.5 by the model against 3 from the experts, and "first" 9.2 against 5; only "person" (5.2) is low. The structural checks that return "could not align your recording" did not fire, so this is the silent case the interface can only cover with its "approximate" wording. This is the clip for Demo B.

### 3.3 Check 2: planted errors (36 reads, scored 2026-11-27, re-scored after the lookup fix in section 4)

Files: `results/tables/serving/planted_sheet.csv`, `planted_results.csv`, `planted_summary.csv`. All 36 reads were recorded in the sheet order with no redo, and all 36 were scored with no app error and no warning (also after the sentence-fit guard was added, section 3.4). Every read is listed, not averaged away. The author judged the planted sound clearly audible on all six substitutions (a listening check done after the scores were known, one listener, the speaker).

Target word accuracy (0 to 10), three normal reads and three planted reads, in the order they were recorded:

| id | word | planted as | normal reads | planted reads | mean change | strict rule |
|---|---|---|---|---|---|---|
| s1 | this | dis | 10.00, 9.97, 9.98 | 8.16, 8.05, 8.10 | -1.88 | **pass** |
| s2 | very | wery | 10.00, 10.00, 10.00 | 9.79, 9.53, 9.70 | -0.33 | pass (small) |
| s3 | think | sink | 10.00, 10.00, 10.00 | 10.00, 10.00, 9.96 | -0.01 | no |
| s4 | three | tree | 10.00, 9.96, 10.00 | 9.82, 9.86, 9.81 | -0.16 | pass (small) |
| s5 | little | leetle | 10.00, 9.86, 9.85 | 10.00, 10.00, 10.00 | +0.09 | no |
| s6 | much | mush | 10.00, 9.95, 9.92 | 10.00, 10.00, 10.00 | +0.04 | no |

- **Flags:** the app flagged the replaced phone in 0 of 18 planted reads and in 0 of 18 normal reads. No substitution passes on flags.
- **Target phone score (0 to 2):** only s1 (1.83, 1.84, 1.96 planted against 1.97, 2.00, 2.00 normal) and s4 (1.46, 1.59, 1.80 against 1.86, 1.94, 1.66) move noticeably; s2, s3, s5 and s6 are within the spread of the normal reads. The phone mispronunciation probability stays at or below 0.09 for every read.
- **Controls:** the other words in the sentences averaged 9.94 for normal reads and 9.95 for planted reads, with 0 flags in both. The feedback did not spill onto words that were read normally, and there were no false alarms.
- **Sentence scores:** the total averaged 8.19 for normal reads and 8.06 for planted reads.
- **Rule outcome (section 2.2, strict reading, section 4):** three of six substitutions pass (this, very, three), but only s1 passes by a meaningful amount, about 1.9 points on a 10-point scale. The feedback is **sensitive to one of six clearly audible planted errors**, weakly sensitive to two, and insensitive to three. It does not flag any of them.

What it shows: the live system does respond to a known change in the target word, specifically and without disturbing neighbouring words, but the response is small or absent for most of the sounds tested, and the "might need practice" flag never fired. This agrees with the real-speech replay (3.1: 2 of 13 expert-scored errors flagged) and with the low-score compression of casebook case 7. What it does not show: how real learners' errors behave (one speaker, imitated and clearly audible errors, no blinding), or why a given sound goes undetected.

### 3.4 Sentence-fit guard: does the alignment show that the wrong sentence was read?

Added 2026-11-28 after the upload button made it easy to try a recording against the wrong sentence: the app scored it normally, because a forced aligner fits any text to any audio. The guard (`src/serving/guard.py`) reads features off the alignment the app already computes and adds the warning `poor_sentence_fit` (shown above the scores, which are still returned). Code and tables: `src/serving/mismatch_check.py`, `results/tables/serving/mismatch_*.csv`.

**Design.** 52 held-out test recordings were chosen by a fixed rule (even spacing over the sorted eligible ids). Each was aligned to its own sentence (matched) and to three other test sentences (mismatched, skipping identical text). The mismatches are synthetic: a real learner's clip scored against someone else's sentence, not a learner who misread a line. Seven alignment features were compared. One stood out: `min_phone_frac`, the share of phones the aligner squeezed to its 30 ms minimum, which is what happens when the text does not fit the sound (AUC 0.974; the other six features were clearly weaker, see `mismatch_summary.csv`). The rule fires at the 95th percentile of the matched clips (0.217, which is 5 of 23 phones); the code uses that value rounded to four places. The feature was chosen after seeing these 52 clips, so the numbers below are the calibration set, not a test.

**Calibration set (52 clips).** The rule flagged 4 of 52 matched alignments (0.077) and 138 of 156 mismatched ones (0.885). Nothing was rejected by the aligner.

**Validation set (rule frozen, nothing re-fitted).** 52 other clips (every second point of a 104-point grid, minus the calibration clips; 49 remained, so 49 matched and 147 mismatched alignments). It flagged 6 of 49 matched alignments (0.122) and 139 of 147 mismatched ones (0.946). Calibration and validation clips do not overlap (checked by `audit_numbers`).

**On the 12 held-out replay clips (Check 1).** The guard flagged 2 of 12, `h11` and `h12`, the two weakest speakers (expert totals 5 and 3); none of the 10 clips with expert total 6 or more was flagged. Scores are unchanged by the guard; only the warning was added. With 12 clips this is an observation, not a rate.

**On the 36 planted-error reads (Check 2).** Re-scored on 2026-11-28 with the guard on, from the same recordings: none of the 36 reads, normal or planted, got `poor_sentence_fit`, and no score changed. So the author's own correct reads of the right sentences produced no false alarm (0 of 18 normal reads), and a single replaced sound in an otherwise correct sentence is invisible to the guard (0 of 18 planted reads). One speaker, so this says little about the false-alarm rate on other voices.

**What it does and does not do.**
- It catches most clips of a different sentence, with a false-alarm rate of roughly 1 in 10 on real learner speech (10 of 101 matched alignments across both sets), concentrated on weaker speakers. The wording of the notice says the recording may not match or was hard to line up, and that the scores may be less reliable.
- It does **not** catch the failure clip `096490020` (section 3.2): that clip was read correctly but aligned a fraction of a second late, and the guard returned no warning for it. Shifted alignments remain a silent failure.
- It does not check what was said. A learner who reads most of the sentence correctly and misreads a word will not trigger it, and a planted substitution of one sound does not trigger it either (next paragraph).
- It is a heuristic with a measured false-alarm rate, calibrated and validated on SpeechOcean762 clips only. It has not been tested on browser-microphone audio from other speakers.

## 4. Deviations log

- **2026-11-27, first run of Check 1.** All 12 recordings and the failure example returned `alignment_failed` ("word_count n != m"), so no model score was produced and none was seen. This was an environment fault, not a result. Diagnosis: MFA caches a dictionary by its file stem; the app's bank writes `prompts.dict`, and the replay bank's different `prompts.dict` reused the cached one, so every token was unknown. Fix: the replay writes its dictionary under a name derived from its content. The re-run confirmed it: all 12 aligned. The selection list and rules above were not changed.
- **2026-11-28, sentence-fit guard.** Added after the main checks (section 3.4). Check 1 was re-run with the guard on; every model score was identical and only the `warnings` column (and timing columns) changed. The guard rule was chosen on one set of clips and checked once, unchanged, on a second set. Check 2 was re-scored with the guard on; the tables did not change.
- **Consequence for the app:** editing the app's prompt bank can trigger the same cache clash until the MFA cache is cleared or the dictionary is renamed. To be written into `docs/REPRODUCE.md`.
- **2026-11-27, Check 2, scoring script.** The first scoring run returned no target-phone score for s5 "little": the bank labels that phone `IH1` and the response labels it `IH`, so the lookup missed it. This is an extraction bug, not a recording problem; the recordings are not touched and the 36 files are scored again with the fixed lookup (word accuracy and controls do not depend on it). Seen before the fix: the target-word accuracies of all 36 reads and the flag counts (0 of 18 planted, 0 of 18 normal).
- **2026-11-27, Check 2, reading of the pass rule.** Section 2.2 says a substitution passes if the planted reads score lower than the normal reads "in all three pairs". The pairing was not defined. It is applied here as: every planted read has a lower target-word accuracy than every normal read of the same substitution (the strict reading; any pairing of the reads gives the same verdict for these data). This was fixed after the word accuracies had been printed, and is recorded for that reason.
