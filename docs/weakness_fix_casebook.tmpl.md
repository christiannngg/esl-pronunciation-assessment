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

- **Symptom.** The MFCC baseline for phone mispronunciation (`phone_mispron_t1.0`, logistic regression) predicted almost no errors: F1 on the error class was {{case.s3.mispron_f1_before}} with macro-F1 {{us33.phone_mispron_t1.0.before_macro_f1}}.
- **How it was measured.** Test macro-F1 and error-class F1, same model before and after the fix, paired speaker-level bootstrap.
- **Diagnosis.** Mispronounced phones are rare, so a model trained on plain accuracy learns to say "fine". The same pattern hit the L2-ARCTIC minority error types.
- **Fix and why.** Class weights plus a decision threshold tuned for macro-F1 on validation, with the same hyper-parameters as before so the change isolates the fix. A fix was kept only if validation showed a clear gain.
- **Before and after.** Macro-F1 {{us33.phone_mispron_t1.0.before_macro_f1}} to {{us33.phone_mispron_t1.0.after_macro_f1}}, change {{us33.phone_mispron_t1.0.delta_macro_f1|+}} [{{us33.phone_mispron_t1.0.delta_macro_f1_lo|+}}, {{us33.phone_mispron_t1.0.delta_macro_f1_hi|+}}]. Error-class F1 {{case.s3.mispron_f1_before}} to {{case.s3.mispron_f1_after}}. On L2-ARCTIC phone error type (4 classes) macro-F1 rose {{case.s3.l2_type_delta|+}} [{{case.s3.l2_type_lo|+}}, {{case.s3.l2_type_hi|+}}].
- **Outcome.** Fixed for detection. The gain is a recall and precision trade, not new information.
- **What remains.** Precision is still low. The app words word and phone feedback as "might need practice", not as errors.
- **Sprint 11 update (US 11.2).** The remaining problem was the operating point of the model of record: at the old default phone-flag threshold it rarely fired on real errors. Choosing the threshold by F2 on validation (recall weighted over precision) and testing once moved test F2 from {{s11.dec.us112_phone_flag.before}} to {{s11.dec.us112_phone_flag.after}}, change {{s11.dec.us112_phone_flag.delta|+}} [{{s11.dec.us112_phone_flag.lo|+}}, {{s11.dec.us112_phone_flag.hi|+}}], Holm p {{s11.dec.us112_phone_flag.p_holm|p}}. This is adopted and served (the new threshold is in the model card). A live check showed the limit that remains: a speaker who said "dis" for "this" was not flagged on the DH, because the model's phone probability there stayed very low, so the flag is a better-tuned screen, not a detector of every substitution.

## 2. Missing prosody cues (Sprint 3, US 3.3)

- **Symptom.** The baseline's sentence scores were weaker than expected.
- **How it was measured.** Test RMSE of the four sentence scores with and without pitch, energy and pause/rate features.
- **Diagnosis.** The error analysis did not point to prosody as the weakest target, so this was a hypothesis check. It paid off anyway: pause, speaking-rate and energy cues were absent from the MFCC statistics.
- **Fix and why.** Add pitch, energy and pause/rate features (pause and rate come from the forced alignment). Kept only if validation RMSE improved by at least 1 % relative.
- **Before and after.** RMSE change for accuracy {{case.s3.prosody_rmse_accuracy|+}}, fluency {{case.s3.prosody_rmse_fluency|+}}, prosodic {{case.s3.prosody_rmse_prosodic|+}}, total {{case.s3.prosody_rmse_total|+}}; all p < 0.001.
- **Outcome.** Fixed, and the gain reached all four sentence scores, including accuracy and total.
- **What remains.** Phone-level and classification tasks did not benefit. The pause features inherit the alignment's boundary accuracy (case 8).

## 3. The wav2vec 2.0 last layer (Sprint 4, US 4.2, 4.3)

- **Symptom.** With frozen features, wav2vec 2.0 sat at or below the MFCC baseline on the L2-ARCTIC tasks, far behind WavLM and HuBERT.
- **How it was measured.** Per-layer probes on validation, then paired test deltas against the layer-12 result.
- **Diagnosis.** A layer-choice failure, as the US 4.2 probes had indicated: single middle layers (6 to 10) recovered the lost performance.
- **Fix and why.** Per-task layer re-selection from layers 6 to 12 on validation. The cheapest change that tests the diagnosis directly.
- **Before and after.** For wav2vec 2.0, L2 phone error {{case.s4.w2v_l2_phone_gain|+}} and L2 word error {{case.s4.w2v_l2_word_gain|+}} macro-F1.
- **Outcome.** Fixed. Most of the headline change in Sprint 4 is this handicap being removed, not a higher ceiling; WavLM stayed the strongest encoder on most tasks, which is why it became the base of the later systems.
- **What remains.** The learned layer-weighted sum that followed stayed near uniform, so it acts as a plain layer average. Reporting all three encoders, not only the validation winner, avoided beating a handicapped baseline.

## 4. Overfitting, over-confidence and an unstable seed (Sprint 5, US 5.3)

- **Symptom.** Early stopping hid overfitting in the fine-tuned models, classification heads were over-confident, and one run of `sent_total` had a training-loss spike.
- **How it was measured.** Train/validation gaps, calibration, and the largest epoch-to-epoch loss ratio per run; test deltas against the base recipe.
- **Diagnosis.** Early stopping on validation hid how far training and validation had separated, and the loss spike was one seed of one run.
- **Fix and why.** Lower encoder learning rate, dropout, masking and partial freezing, each tried as a variant and chosen on validation by a declared rule.
- **Before and after.** The loss ratio fell from {{case.s5.loss_ratio_base}} to {{case.s5.loss_ratio_fixed_low}}-{{case.s5.loss_ratio_fixed_high}} in all five re-runs. On test, sentence accuracy RMSE went from {{us53.sent_accuracy.test_before}} to {{us53.sent_accuracy.test_after}}, change {{us53.sent_accuracy.d_vs_base|+}} [{{us53.sent_accuracy.d_vs_base_lo|+}}, {{us53.sent_accuracy.d_vs_base_hi|+}}], which is **worse**.
- **Outcome.** The stability problem was fixed (it vanished in every variant, so it cannot be credited to one setting). Test did not improve on the sentence tasks. Validation could not rank the variants: for sentence accuracy every variant beat the base by {{case.s5.val_gain_low}}-{{case.s5.val_gain_high}} RMSE on validation and none beat it on test (worse by {{case.s5.test_loss_low}} to {{case.s5.test_loss_high}}).
- **What remains.** Validation has only 19 speakers, so the selected variant is partly the luckiest one. The selection followed the declared rule; overriding it after seeing test would be using test to veto validation, so it is reported as a disclosed decision.

## 5. Negative transfer onto mispronunciation detection (Sprint 6, US 6.2, 6.3)

- **Symptom.** One shared encoder with seven heads and equal loss weights made `phone_mispron_t1.0` worse than its single-task model.
- **How it was measured.** Test macro-F1 for the head, single-task against multi-task, paired bootstrap, plus the share of the shared encoder's gradient taken by each head.
- **Diagnosis.** The head is starved. Under equal weights it gets {{grad_share.phone_mispron_t1.0}} of the encoder's gradient, against {{grad_share.sent_fluency}} for sentence fluency and {{grad_share.sent_prosodic}} for sentence prosody; the sentence heads together hold {{case.s6.sentence_heads_gradient_pct}} %.
- **Fix and why.** GradNorm with alpha 1.5, which balances the heads' gradient norms during training. It was one of several loss-balancing schemes screened (regrouping and uncertainty weighting were the others) and the only one that brought the head back without a significant loss on any other head.
- **Before and after.** Single-task {{mt.MT-full.phone_mispron_t1.0.st_test}} against equal-weight multi-task {{mt.MT-full.phone_mispron_t1.0.cand_test}}, change {{mt.MT-full.phone_mispron_t1.0.d_vs_st|+}} [{{mt.MT-full.phone_mispron_t1.0.d_vs_st_lo|+}}, {{mt.MT-full.phone_mispron_t1.0.d_vs_st_hi|+}}], p {{mt.MT-full.phone_mispron_t1.0.d_vs_st_p|p}}. With GradNorm: {{mt.MT-GN15.phone_mispron_t1.0.cand_test}}, change {{mt.MT-GN15.phone_mispron_t1.0.d_vs_st|+}} [{{mt.MT-GN15.phone_mispron_t1.0.d_vs_st_lo|+}}, {{mt.MT-GN15.phone_mispron_t1.0.d_vs_st_hi|+}}], p {{mt.MT-GN15.phone_mispron_t1.0.d_vs_st_p|p}}.
- **Outcome.** Fixed: parity with the single-task model is restored. The claim is parity at one encoder instead of seven, not an improvement.
- **What remains (disclosures).** Five candidates were screened on 19 validation speakers, the test intervals are not corrected for the 35 head-candidate comparisons, alpha took only two values, and there is no GradNorm run for the L2-ARCTIC heads.

## 6. The child/teen mispronunciation gap (Sprint 8, US 8.1 to 8.3): a negative result

- **Symptom.** On the test speakers, child/teen macro-F1 on `phone_mispron_t1.0` is below adults': {{age_gap.MT-GN15.phone_mispron_t1.0.child_value}} against {{age_gap.MT-GN15.phone_mispron_t1.0.adult_value}} for the model of record, a gap of {{age_gap.MT-GN15.phone_mispron_t1.0.adverse_gap}} [{{age_gap.MT-GN15.phone_mispron_t1.0.lo}}, {{age_gap.MT-GN15.phone_mispron_t1.0.hi}}] (raw p {{age_gap.MT-GN15.phone_mispron_t1.0.p_raw|p}}, Holm-adjusted p < 0.05). It is the only age gap that survives Holm correction across the seven heads.
- **How it was measured.** Speaker-level bootstrap on the test speakers (64 of them child/teen); an ablation chain (features, fine-tuning, sharing) and a ranking-versus-calibration split of the recall gap.
- **Diagnosis.** Pretrained features favour adults, fine-tuning is neutral, and multi-task sharing widens the gap by {{ablation.sharing (GradNorm).phone_mispron_t1.0.delta_gap|+}} [{{ablation.sharing (GradNorm).phone_mispron_t1.0.gap_lo|+}}, {{ablation.sharing (GradNorm).phone_mispron_t1.0.gap_hi|+}}], which is suggestive only (Holm p = {{ablation.sharing (GradNorm).phone_mispron_t1.0.p_holm}}). The recall gap looked mostly like calibration at a shared threshold.
- **Fix and why.** Two inexpensive families, screened by speaker-grouped cross-validation before any test run: group-aware loss reweighting and pitch/formant-shifted adult speech as child-like augmentation. Only one candidate was eligible under the pre-declared rule, so it was tested once on the test speakers.
- **Before and after.** The re-run control scores macro-F1 {{case.s8.control_f1_adult}} for adults and {{case.s8.control_f1_child}} for child/teen speakers. With the augmentation the target head's error rose {{case.s8.f2_target_error_change|+}} [{{case.s8.f2_target_error_lo|+}}, {{case.s8.f2_target_error_hi|+}}]; the gap went from {{us83.phone_mispron_t1.0.gap_control}} to {{us83.phone_mispron_t1.0.gap_fix}}, change {{us83.phone_mispron_t1.0.gap_delta|+}} [{{us83.phone_mispron_t1.0.gap_lo|+}}, {{us83.phone_mispron_t1.0.gap_hi|+}}], p {{us83.phone_mispron_t1.0.gap_p|p}}.
- **A corrected diagnosis.** Per-age-group thresholds, which the calibration reading predicted would help, did not: the gap went from {{case.s8.thr_gap_default}} to {{case.s8.thr_gap_per_group}}. Equalising recall is not the same as closing the F1 gap, because child/teen positives are rarer and ranked worse.
- **Outcome.** Negative result. All three pre-declared acceptance rules failed, so the fix was not adopted and the delivered model keeps the gap.
- **What remains.** The gap is documented as a limitation with its size and interval. What would plausibly help is more real child/teen speech with phone-level labels, which this project does not have. This is untested.
- **Sprint 11.** A further attempt on this gap (US 11.8) was planned as optional and not run, to protect the freeze; the negative result above stands as the project's last word on it.

## 7. Low-score compression, W8 (Sprints 3 to 5)

- **Symptom.** Word and phone scores are predicted too close to the average, so the words that are really bad look fine. Fine-tuning made it slightly worse.
- **How it was measured.** Slope of prediction on truth and the bias in the lowest score bin. Word accuracy slope {{case.w8.word_slope_frozen}} frozen, {{case.w8.word_slope_ft}} fine-tuned; phone score {{case.w8.phone_slope_frozen}} frozen, {{case.w8.phone_slope_ft}} fine-tuned.
- **Diagnosis.** Few training items have low scores, and the model regresses to the mean where data is thinnest.
- **Fix and why.** Sprint 3 tried oversampling low scores. It lowered the over-prediction of low items but shifted everything down: RMSE for the phone random forest went from {{case.s3.resample_phone_rf_before}} to {{case.s3.resample_phone_rf_after}} and for the word model from {{case.s3.resample_word_rf_before}} to {{case.s3.resample_word_rf_after}}, so it was not selected.
- **Outcome.** Open. No variant in Sprint 5 targeted it either.
- **Sprint 11 update.** Two further fixes were tried with the rules fixed in advance. Post-hoc calibration maps for word accuracy (isotonic, variance matching, US 11.3) did not meet the rule: the best one reduced validation low-bin bias from {{s11.dec.us113_word_map.before}} to {{s11.dec.us113_word_map.after}}, a reduction of {{s11.dec.us113_word_map.delta}} that is short of the rule, so none was adopted. A concordance (CCC) loss on the word and phone heads (US 11.6) was not eligible either (best summed slope gain {{s11.dec.us116_ccc.delta}} on validation). What did help is context: the composite of case 9 raised word-accuracy PCC, but compression of low scores was not the quantity it was tested on.
- **What remains.** A loss that re-weights low scores is untested. The app presents estimates, not a grade, and labels words by rating rather than by score.

## 8. Alignment sensitivity of word and phone feedback (Sprint 9, US 9.1)

- **Symptom.** Training used batch forced alignment with speaker adaptation; the app aligns one recording. Word and phone feedback depends on where the phone boundaries fall.
- **How it was measured.** {{align.n_clips|int}} SpeechOcean762 utterances run twice through the same model: stored alignment against live `mfa align_one`.
- **Diagnosis.** {{serving.align.phones_over_100ms|int}} of {{serving.align.phones_total|int}} phones differ by more than 100 ms, in {{serving.align.clips_with_phones_over_100ms|int}} clips, mostly one local patch of neighbouring phones. One clip is shifted by up to {{align.max_boundary_ms|int}} ms over most of the utterance. The median of the largest boundary change per clip is {{align.median_max_boundary_ms|int}} ms.
- **Before and after.** Sentence scores do not depend on the alignment: the largest change in sentence total is {{align.max_abs_change_sentence_total|int}}. Word accuracy moves by {{align.mean_abs_change_word_accuracy}} on average, and phone flags change in {{align.clips_with_changed_flags|int}} clip (up to {{align.max_flags_changed_in_one_clip|int}} flags).
- **Fix and why.** No detector was adopted: a simple one flagged two clips but missed the worst one. The interface states that word and phone feedback is approximate and uses "might need practice" wording; alignment failures return an error, never scores.
- **Outcome.** Measured and disclosed, not removed. Word and phone feedback is dependable in 29 of 30 clips up to small shifts and unreliable in about 1 of 30.
- **Sprint 11 update (US 11.4, evaluations D and E).** Two ideas for detecting bad alignment were tested and neither was adopted: a phone-error-rate guard from the recognizer, which caught most deliberately mismatched sentences but also flagged some matched ones, and a boundary-disagreement check, which flagged the known bad clip and also some good ones. The warning stays a documented limit, not a feature.
- **What remains.** Alignment is about {{serving.latency.alignment_share_pct|int}} % of the roughly {{serving.latency.end_to_end_s|int}} seconds per recording. A confidence signal from the aligner's likelihood is a candidate and untested. The check covers 30 clips of one corpus; browser-microphone recordings may align differently.

## 9. Word and phone heads blind to context and to what was said (Sprint 11, US 11.4 and 11.5)

- **Symptom.** Against the published GOPT result, the project's word and phone scores trail, and in the live demo a substituted sound ("dis" for "this") was not flagged. The model of record scores each phone from its own acoustic pooling, with no view of the neighbouring phones and no record of what was actually heard.
- **How it was measured.** Test PCC for word accuracy and phone score, macro-F1 for mispronunciation, paired speaker bootstrap against the three-seed MT-GN15, Holm correction over the seven Sprint 11 tests (H7). The composite's own interval is compared with GOPT's published value, with the rule that a published value inside our interval is "not distinguishable".
- **Diagnosis.** Two missing inputs: phone context, and an independent recognizer's reading of the phones. The recognizer alone is a high-recall, low-precision detector; it responds to planted substitutions but its raw mismatch alone is not a good flag.
- **Fix and why.** A two-layer transformer over the phone tokens (US 11.5) with recognizer outcome and GOP as extra token features, chosen after validation as the post-hoc candidate `ctxgop_wp`. A simpler fusion of recognizer features with the MT-GN15 flag (US 11.4) was adopted by its rule but not served.
- **Before and after.** Word accuracy PCC {{s11.heads.word_accuracy.ref}} to {{s11.heads.word_accuracy.cand}}, change {{s11.heads.word_accuracy.delta|+}} [{{s11.heads.word_accuracy.lo|+}}, {{s11.heads.word_accuracy.hi|+}}], Holm p {{s11.heads.word_accuracy.p_holm|p}}. Phone score PCC {{s11.heads.phone_score.ref}} to {{s11.heads.phone_score.cand}}, change {{s11.heads.phone_score.delta|+}} [{{s11.heads.phone_score.lo|+}}, {{s11.heads.phone_score.hi|+}}]. Mispronunciation macro-F1 {{s11.heads.phone_mispron_t1.0.ref}} to {{s11.heads.phone_mispron_t1.0.cand}}, change {{s11.heads.phone_mispron_t1.0.delta|+}} [{{s11.heads.phone_mispron_t1.0.lo|+}}, {{s11.heads.phone_mispron_t1.0.hi|+}}]. The fusion alone: macro-F1 {{s11.dec.us114_fusion.before}} to {{s11.dec.us114_fusion.after}}, change {{s11.dec.us114_fusion.delta|+}} [{{s11.dec.us114_fusion.lo|+}}, {{s11.dec.us114_fusion.hi|+}}]. The published GOPT word PCC is {{s11.heads.word_accuracy.gopt}} and phone PCC {{s11.heads.phone_score.gopt}} (different corpus split, so a reference point, not a head-to-head).
- **Outcome.** Improved offline. The composite is adopted by the pre-declared rule but not served: the demo keeps MT-GN15 with the recognizer's "heard as" shown as information only, because the serving path for the composite was judged a day of work against a six-day budget.
- **What remains.** The composite was chosen after seeing other candidates, so it is labelled post-hoc. The adopted fusion never fires on planted substitutions because its threshold is set for precision, so the demo's worst case is not fixed by it. Any recall-oriented fusion would be a new system and a new test look.
