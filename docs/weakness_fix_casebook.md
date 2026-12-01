<!-- Template. Do not edit docs/weakness_fix_casebook.md by hand: run `python -m src.evaluation.render_casebook`. Every number is a double-brace placeholder resolved from results/final/numbers.json. -->

# Weakness-to-fix casebook

Nine weaknesses found while building the pronunciation assessor, what was tried, and what happened. Each case has the same fields: **symptom**, **how it was measured**, **diagnosis**, **fix and why**, **before and after**, **outcome**, **what remains**. All intervals are 95 % speaker-level bootstrap intervals on the held-out test speakers unless a case says otherwise. Every number is read from `results/final/numbers.json`, which `report_final` checks against the sprint tables (the few that exist only in a sprint document are checked as exact sentences).

| #   | case                                                               | sprint | outcome                                      |
| --- | ------------------------------------------------------------------ | ------ | -------------------------------------------- |
| 1   | Class imbalance: the baseline predicts almost no mispronunciations | 3, 11  | **fixed for detection**; precision stays low |
| 2   | Sentence scores missing pause, rate and pitch cues                 | 3      | **fixed**                                    |
| 3   | wav2vec 2.0 last layer unusable                                    | 4      | **fixed**                                    |
| 4   | Hidden overfitting, over-confident heads, one unstable seed        | 5      | **stability fixed; test did not improve**    |
| 5   | Negative transfer onto mispronunciation detection                  | 6      | **fixed by GradNorm** (with disclosures)     |
| 6   | Child/teen mispronunciation gap                                    | 8      | **negative result**                          |
| 7   | Low-score compression (W8)                                         | 3-5, 11 | **open** (maps and CCC loss tried, not adopted) |
| 8   | Alignment sensitivity of word and phone feedback                   | 9, 11  | **measured and disclosed**                   |
| 9   | Word and phone heads blind to context and to what was said         | 11     | **improved offline** (word PCC); not served  |

The pattern across the cases: fixes worked where the cause was a decision rule (1), missing features (2), a layer choice (3) or a loss balance (5). They did not work where the cause is the data: scarce low scores and scarce child/teen mispronunciations (6, 7), or validation sets too small to rank variants (4).

---

## 1. Class imbalance (Sprint 3, US 3.3)

- **Symptom.** The MFCC baseline for phone mispronunciation (`phone_mispron_t1.0`, logistic regression) predicted almost no errors: F1 on the error class was 0.03 with macro-F1 0.504.
- **How it was measured.** Test macro-F1 and error-class F1, same model before and after the fix, paired speaker-level bootstrap.
- **Diagnosis.** Mispronounced phones are rare, so a model trained on plain accuracy learns to say "fine". The same pattern hit the L2-ARCTIC minority error types.
- **Fix and why.** Class weights plus a decision threshold tuned for macro-F1 on validation, with the same hyper-parameters as before so the change isolates the fix. A fix was kept only if validation showed a clear gain.
- **Before and after.** Macro-F1 0.504 to 0.574, change +0.070 [+0.050, +0.084]. Error-class F1 0.03 to 0.18. On L2-ARCTIC phone error type (4 classes) macro-F1 rose +0.149 [+0.132, +0.163].
- **Outcome.** Fixed for detection. The gain is a recall and precision trade, not new information.
- **What remains.** Precision is still low. The app words word and phone feedback as "might need practice", not as errors.
- **Sprint 11 update (US 11.2).** The remaining problem was the operating point of the model of record: at the old default phone-flag threshold it rarely fired on real errors. Choosing the threshold by F2 on validation (recall weighted over precision) and testing once moved test F2 from 0.339 to 0.461, change +0.122 [+0.094, +0.146], Holm p < 0.002. This is adopted and served (the new threshold is in the model card). A live check showed the limit that remains: a speaker who said "dis" for "this" was not flagged on the DH, because the model's phone probability there stayed very low, so the flag is a better-tuned screen, not a detector of every substitution.

## 2. Missing prosody cues (Sprint 3, US 3.3)

- **Symptom.** The baseline's sentence scores were weaker than expected.
- **How it was measured.** Test RMSE of the four sentence scores with and without pitch, energy and pause/rate features.
- **Diagnosis.** The error analysis did not point to prosody as the weakest target, so this was a hypothesis check. It paid off anyway: pause, speaking-rate and energy cues were absent from the MFCC statistics.
- **Fix and why.** Add pitch, energy and pause/rate features (pause and rate come from the forced alignment). Kept only if validation RMSE improved by at least 1 % relative.
- **Before and after.** RMSE change for accuracy -0.085, fluency -0.116, prosodic -0.116, total -0.101; all p < 0.001.
- **Outcome.** Fixed, and the gain reached all four sentence scores, including accuracy and total.
- **What remains.** Phone-level and classification tasks did not benefit. The pause features inherit the alignment's boundary accuracy (case 8).

## 3. The wav2vec 2.0 last layer (Sprint 4, US 4.2, 4.3)

- **Symptom.** With frozen features, wav2vec 2.0 sat at or below the MFCC baseline on the L2-ARCTIC tasks, far behind WavLM and HuBERT.
- **How it was measured.** Per-layer probes on validation, then paired test deltas against the layer-12 result.
- **Diagnosis.** A layer-choice failure, as the US 4.2 probes had indicated: single middle layers (6 to 10) recovered the lost performance.
- **Fix and why.** Per-task layer re-selection from layers 6 to 12 on validation. The cheapest change that tests the diagnosis directly.
- **Before and after.** For wav2vec 2.0, L2 phone error +0.090 and L2 word error +0.072 macro-F1.
- **Outcome.** Fixed. Most of the headline change in Sprint 4 is this handicap being removed, not a higher ceiling; WavLM stayed the strongest encoder on most tasks, which is why it became the base of the later systems.
- **What remains.** The learned layer-weighted sum that followed stayed near uniform, so it acts as a plain layer average. Reporting all three encoders, not only the validation winner, avoided beating a handicapped baseline.

## 4. Overfitting, over-confidence and an unstable seed (Sprint 5, US 5.3)

- **Symptom.** Early stopping hid overfitting in the fine-tuned models, classification heads were over-confident, and one run of `sent_total` had a training-loss spike.
- **How it was measured.** Train/validation gaps, calibration, and the largest epoch-to-epoch loss ratio per run; test deltas against the base recipe.
- **Diagnosis.** Early stopping on validation hid how far training and validation had separated, and the loss spike was one seed of one run.
- **Fix and why.** Lower encoder learning rate, dropout, masking and partial freezing, each tried as a variant and chosen on validation by a declared rule.
- **Before and after.** The loss ratio fell from 5.35 to 0.86-0.98 in all five re-runs. On test, sentence accuracy RMSE went from 1.071 to 1.101, change +0.030 [+0.005, +0.063], which is **worse**.
- **Outcome.** The stability problem was fixed (it vanished in every variant, so it cannot be credited to one setting). Test did not improve on the sentence tasks. Validation could not rank the variants: for sentence accuracy every variant beat the base by 0.006-0.039 RMSE on validation and none beat it on test (worse by 0.007 to 0.033).
- **What remains.** Validation has only 19 speakers, so the selected variant is partly the luckiest one. The selection followed the declared rule; overriding it after seeing test would be using test to veto validation, so it is reported as a disclosed decision.

## 5. Negative transfer onto mispronunciation detection (Sprint 6, US 6.2, 6.3)

- **Symptom.** One shared encoder with seven heads and equal loss weights made `phone_mispron_t1.0` worse than its single-task model.
- **How it was measured.** Test macro-F1 for the head, single-task against multi-task, paired bootstrap, plus the share of the shared encoder's gradient taken by each head.
- **Diagnosis.** The head is starved. Under equal weights it gets 0.045 of the encoder's gradient, against 0.254 for sentence fluency and 0.244 for sentence prosody; the sentence heads together hold 73 %.
- **Fix and why.** GradNorm with alpha 1.5, which balances the heads' gradient norms during training. It was one of several loss-balancing schemes screened (regrouping and uncertainty weighting were the others) and the only one that brought the head back without a significant loss on any other head.
- **Before and after.** Single-task 0.680 against equal-weight multi-task 0.654, change -0.026 [-0.045, -0.009], p = 0.004. With GradNorm: 0.681, change +0.001 [-0.012, +0.012], p = 0.896.
- **Outcome.** Fixed: parity with the single-task model is restored. The claim is parity at one encoder instead of seven, not an improvement.
- **What remains (disclosures).** Five candidates were screened on 19 validation speakers, the test intervals are not corrected for the 35 head-candidate comparisons, alpha took only two values, and there is no GradNorm run for the L2-ARCTIC heads.

## 6. The child/teen mispronunciation gap (Sprint 8, US 8.1 to 8.3): a negative result

- **Symptom.** On the test speakers, child/teen macro-F1 on `phone_mispron_t1.0` is below adults': 0.584 against 0.709 for the model of record, a gap of 0.125 [0.083, 0.173] (raw p < 0.002, Holm-adjusted p < 0.05). It is the only age gap that survives Holm correction across the seven heads.
- **How it was measured.** Speaker-level bootstrap on the test speakers (64 of them child/teen); an ablation chain (features, fine-tuning, sharing) and a ranking-versus-calibration split of the recall gap.
- **Diagnosis.** Pretrained features favour adults, fine-tuning is neutral, and multi-task sharing widens the gap by +0.030 [+0.009, +0.048], which is suggestive only (Holm p = 0.120). The recall gap looked mostly like calibration at a shared threshold.
- **Fix and why.** Two inexpensive families, screened by speaker-grouped cross-validation before any test run: group-aware loss reweighting and pitch/formant-shifted adult speech as child-like augmentation. Only one candidate was eligible under the pre-declared rule, so it was tested once on the test speakers.
- **Before and after.** The re-run control scores macro-F1 0.717 for adults and 0.597 for child/teen speakers. With the augmentation the target head's error rose +0.038 [+0.016, +0.061]; the gap went from 0.120 to 0.154, change +0.035 [-0.017, +0.075], p = 0.256.
- **A corrected diagnosis.** Per-age-group thresholds, which the calibration reading predicted would help, did not: the gap went from 0.124 to 0.132. Equalising recall is not the same as closing the F1 gap, because child/teen positives are rarer and ranked worse.
- **Outcome.** Negative result. All three pre-declared acceptance rules failed, so the fix was not adopted and the delivered model keeps the gap.
- **What remains.** The gap is documented as a limitation with its size and interval. What would plausibly help is more real child/teen speech with phone-level labels, which this project does not have. This is untested.
- **Sprint 11.** A further attempt on this gap (US 11.8) was planned as optional and not run, to protect the freeze; the negative result above stands as the project's last word on it.

## 7. Low-score compression, W8 (Sprints 3 to 5)

- **Symptom.** Word and phone scores are predicted too close to the average, so the words that are really bad look fine. Fine-tuning made it slightly worse.
- **How it was measured.** Slope of prediction on truth and the bias in the lowest score bin. Word accuracy slope 0.200 frozen, 0.168 fine-tuned; phone score 0.342 frozen, 0.275 fine-tuned.
- **Diagnosis.** Few training items have low scores, and the model regresses to the mean where data is thinnest.
- **Fix and why.** Sprint 3 tried oversampling low scores. It lowered the over-prediction of low items but shifted everything down: RMSE for the phone random forest went from 0.358 to 0.408 and for the word model from 1.739 to 1.985, so it was not selected.
- **Outcome.** Open. No variant in Sprint 5 targeted it either.
- **Sprint 11 update.** Two further fixes were tried with the rules fixed in advance. Post-hoc calibration maps for word accuracy (isotonic, variance matching, US 11.3) did not meet the rule: the best one reduced validation low-bin bias from 4.058 to 3.276, a reduction of 0.193 that is short of the rule, so none was adopted. A concordance (CCC) loss on the word and phone heads (US 11.6) was not eligible either (best summed slope gain 0.089 on validation). What did help is context: the composite of case 9 raised word-accuracy PCC, but compression of low scores was not the quantity it was tested on.
- **What remains.** A loss that re-weights low scores is untested. The app presents estimates, not a grade, and labels words by rating rather than by score.

## 8. Alignment sensitivity of word and phone feedback (Sprint 9, US 9.1)

- **Symptom.** Training used batch forced alignment with speaker adaptation; the app aligns one recording. Word and phone feedback depends on where the phone boundaries fall.
- **How it was measured.** 30 SpeechOcean762 utterances run twice through the same model: stored alignment against live `mfa align_one`.
- **Diagnosis.** 41 of 500 phones differ by more than 100 ms, in 12 clips, mostly one local patch of neighbouring phones. One clip is shifted by up to 980 ms over most of the utterance. The median of the largest boundary change per clip is 55 ms.
- **Before and after.** Sentence scores do not depend on the alignment: the largest change in sentence total is 0. Word accuracy moves by 0.111 on average, and phone flags change in 1 clip (up to 7 flags).
- **Fix and why.** No detector was adopted: a simple one flagged two clips but missed the worst one. The interface states that word and phone feedback is approximate and uses "might need practice" wording; alignment failures return an error, never scores.
- **Outcome.** Measured and disclosed, not removed. Word and phone feedback is dependable in 29 of 30 clips up to small shifts and unreliable in about 1 of 30.
- **Sprint 11 update (US 11.4, evaluations D and E).** Two ideas for detecting bad alignment were tested and neither was adopted: a phone-error-rate guard from the recognizer, which caught most deliberately mismatched sentences but also flagged some matched ones, and a boundary-disagreement check, which flagged the known bad clip and also some good ones. The warning stays a documented limit, not a feature.
- **What remains.** Alignment is about 97 % of the roughly 4 seconds per recording. A confidence signal from the aligner's likelihood is a candidate and untested. The check covers 30 clips of one corpus; browser-microphone recordings may align differently.

## 9. Word and phone heads blind to context and to what was said (Sprint 11, US 11.4 and 11.5)

- **Symptom.** Against the published GOPT result, the project's word and phone scores trail, and in the live demo a substituted sound ("dis" for "this") was not flagged. The model of record scores each phone from its own acoustic pooling, with no view of the neighbouring phones and no record of what was actually heard.
- **How it was measured.** Test PCC for word accuracy and phone score, macro-F1 for mispronunciation, paired speaker bootstrap against the three-seed MT-GN15, Holm correction over the seven Sprint 11 tests (H7). The composite's own interval is compared with GOPT's published value, with the rule that a published value inside our interval is "not distinguishable".
- **Diagnosis.** Two missing inputs: phone context, and an independent recognizer's reading of the phones. The recognizer alone is a high-recall, low-precision detector; it responds to planted substitutions but its raw mismatch alone is not a good flag.
- **Fix and why.** A two-layer transformer over the phone tokens (US 11.5) with recognizer outcome and GOP as extra token features, chosen after validation as the post-hoc candidate `ctxgop_wp`. A simpler fusion of recognizer features with the MT-GN15 flag (US 11.4) was adopted by its rule but not served.
- **Before and after.** Word accuracy PCC 0.462 to 0.575, change +0.113 [+0.086, +0.141], Holm p < 0.002. Phone score PCC 0.563 to 0.583, change +0.020 [-0.000, +0.040]. Mispronunciation macro-F1 0.681 to 0.717, change +0.036 [+0.017, +0.057]. The fusion alone: macro-F1 0.654 to 0.666, change +0.012 [+0.005, +0.020]. The published GOPT word PCC is 0.533 and phone PCC 0.612 (different corpus split, so a reference point, not a head-to-head).
- **Outcome.** Improved offline. The composite is adopted by the pre-declared rule but not served: the demo keeps MT-GN15 with the recognizer's "heard as" shown as information only, because the serving path for the composite was judged a day of work against a six-day budget.
- **What remains.** The composite was chosen after seeing other candidates, so it is labelled post-hoc. The adopted fusion never fires on planted substitutions because its threshold is set for precision, so the demo's worst case is not fixed by it. Any recall-oriented fusion would be a new system and a new test look.
