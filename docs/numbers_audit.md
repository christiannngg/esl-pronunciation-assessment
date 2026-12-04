# Independent numbers audit

Registry entries re-read from source: 835. Checks run: 2404. Failures: 0.

## Checks by kind

- `ci.point_inside_interval`: 61
- `docs.traceable_decimals`: 368
- `external.acoustic_model`: 10
- `external.diff`: 7
- `external.gopt_interval`: 6
- `external.gopt_value`: 7
- `external.ladder_matches_slices`: 24
- `external.mse_from_rmse`: 1
- `external.one_published_row`: 7
- `external.our_pcc_source_row`: 6
- `external.ours_matches_slices`: 6
- `external.provenance`: 10
- `external.same_test_items`: 6
- `external.same_test_set_flag`: 7
- `external.value_in_verbatim_row`: 20
- `external.verdict`: 7
- `guard.cal_rate`: 2
- `guard.no_overlap`: 2
- `guard.rule_in_code`: 1
- `guard.val_counts`: 2
- `heldout.all_test_split`: 1
- `heldout.expert_error_threshold_exists`: 1
- `heldout.flag_confusion`: 3
- `heldout.flagged`: 1
- `heldout.n_phones`: 1
- `heldout.n_recordings`: 1
- `heldout.n_words`: 1
- `heldout.selection_matches`: 1
- `heldout.sentence_stats`: 12
- `heldout.word_mae`: 1
- `heldout.word_pearson`: 1
- `planted.accuracy_lists`: 12
- `planted.all_http_200`: 1
- `planted.flag_counts`: 12
- `planted.n_reads`: 1
- `planted.no_guard_warning`: 1
- `planted.totals`: 2
- `registry.groups_complete`: 8
- `registry.prose_evidence_present`: 43
- `registry.prose_value_in_evidence`: 43
- `registry.unique_keys`: 1
- `registry.unique_row`: 792
- `registry.value_matches_source`: 792
- `t2.ci_excludes_zero_flag`: 16
- `t2.delta_inside_ci`: 16
- `t2.holm_flag`: 16
- `t2.holm_recomputed`: 16
- `t2.improvement_pct`: 16
- `t2.p_floor`: 16
- `t2.p_resolution`: 16

## Failures

- none

## Notes for manual review

- Holm family H1: m = 9
- Holm family H2: m = 7
- Check 1 words with expert accuracy < 7: n = 9, min model score among them = 6.13
- Check 1 expert-error threshold reproducing 13: expert_phone_score < 1.0
- Check 2 recomputed: s1 this: mean change -1.88, strict rule pass
- Check 2 recomputed: s2 very: mean change -0.33, strict rule pass
- Check 2 recomputed: s3 think: mean change -0.01, strict rule no
- Check 2 recomputed: s4 three: mean change -0.16, strict rule pass
- Check 2 recomputed: s5 little: mean change +0.09, strict rule no
- Check 2 recomputed: s6 much: mean change +0.04, strict rule no
- Check 2 control-word accuracy: normal 9.94, planted 9.95
- Guard on the 12 held-out clips: h11 (5), h12 (3) flagged (expert total in brackets).
- docs/weakness_fix_casebook.md: every decimal traceable
- docs/us92_no_participants.md: 4 decimals not traceable to the registry or raw CSVs (manual review): 2.7@L94, 6.1@L95, 6.1@L95, 3.1@L125
- README.md: 1 decimals not traceable to the registry or raw CSVs (manual review): 3.10@L82
- docs/model_card.md: 2 decimals not traceable to the registry or raw CSVs (manual review): 9.6@L7, 6.1@L44
- Manual review of the 4 remaining us92 decimals (2026-11-27): 2.7 = model total 5.7135 minus expert 3 for h12 (heldout_replay.csv); 6.1 = the 6.13 minimum above, rounded; 3.1 = a section cross-reference. Failure-example word scores 9.2, 9.9, 8.5, 9.2, 5.2 match heldout_failure_example_words.csv. README 3.10 is the Python version; model_card 6.1 is the same 6.13 minimum. docs/methodology.md and docs/REPRODUCE.md are not scanned: they hold configuration values (learning rates, epochs) and no results.
