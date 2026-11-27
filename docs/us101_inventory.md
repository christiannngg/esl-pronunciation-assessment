# US 10.1 inventory: every number and figure the final package can contain

Status: draft, 2026-11-24 (iteration 0). Aggregation only: nothing here retrains a model or edits an earlier result. All values are **test**, copied by script from the files named below. `report_final` (iteration 1) will read these same files and write `results/final/numbers.json`; the slides and script may use only keys from that file.

## 1. Local availability check (G0, lab-copy item)

- Prediction bundles: `results/analysis/us71/` holds 66 `.npz` files (systems B, F, FT-base, FT-stab, MT-full for 9 tasks; MT-GN15, S8-F0, S8-FIX for 7 SO762 tasks). **All local.**
- Tables: 12,000+ rows across `results/tables/**`, all local.
- Serving checkpoint: `results/models/multitask/mt63_gradnorm_a15/so762/fold0_seed0.pt` is local (all of `results/models` is 2.7 GB, local).
- Not stored as bundles: MT-GN05 and MT-regroup (their numbers exist only in `us63_heads.csv` and `us62_pairs.csv`). They are appendix-only, so this is fine.
- Nothing found that exists only on the lab. If you know of lab-only files (for example MFA outputs or logs), tell me; the final lab copy-off is still scheduled for Dec 11.

## 2. Findings that change the plan

1. **MT-GN15 has no interval in `us71_systems.csv`** (`lo`/`hi` are empty). Its uncertainty exists only as paired deltas in `us71_pairs.csv`. So figure F1 shows intervals for B, F, FT-base and MT-full, and MT-GN15 as a point with its paired delta against FT-base in the text, unless we recompute its interval from the bundle with `report_us71_pairs` machinery (reads only, no training). Decision proposed: recompute the interval from the `MT-GN15__*.npz` bundles, same speaker bootstrap, and record it in `numbers.json` as a derived number.
2. **MT-GN15 covers 7 SO762 tasks only.** The plan said "B, F, FT, MT-GN15 on 9 tasks"; for the 2 L2-ARCTIC tasks the multi-task column is MT-full (no GradNorm run). The ladder table labels this explicitly.
3. **Latency is only in prose** (`docs/us91_iter1_results.md`: forward 0.09 s median, p90 0.11 s; alignment about 3.5 s, `docs/us91_backend.md`: about 4 s total). `numbers.json` needs a CSV source to recompute from, so iteration 1 writes `results/tables/serving/latency.csv` from a timing run, or the slides quote the doc as the source and the number is marked "not recomputed".
4. **Baseline fits for Demo C:** not checked yet (open item O8, see section 6).

## 3. Headline family for multiple-comparison correction (declared before T2 is generated)

- **H1 (pretrained beats handcrafted):** B vs FT-base on the 9 tasks, Holm-adjusted across the 9 p-values.
- **H2 (multi-task parity):** FT-base vs MT-GN15 on the 7 SO762 tasks, Holm-adjusted across the 7 p-values; read together with the interval, because a non-significant difference is not proof of parity.
- Everything else (B to F, F to FT, MT-full comparisons, subgroup slices) is exploratory and shown unadjusted, labelled as such. The age-gap family keeps the family B definition already used in `us81_gap_change.csv` (`p_holm`).

## 4. Numbers (2-3 decimals as stored) and sources

### 4a. Systems ladder (T1/F1): `results/tables/midterm/us71_systems.csv`, column `test`

| task | metric | B | F | FT-base | MT-GN15 | MT-full |
|---|---|---|---|---|---|---|
| sent_accuracy | rmse | 1.212 | 1.113 | 1.071 | 1.063 | 1.070 |
| sent_fluency | rmse | 0.957 | 0.915 | 0.870 | 0.880 | 0.887 |
| sent_prosodic | rmse | 0.997 | 0.901 | 0.902 | 0.910 | 0.914 |
| sent_total | rmse | 1.180 | 1.114 | 1.066 | 1.061 | 1.055 |
| word_accuracy | rmse | 1.687 | 1.633 | 1.598 | 1.607 | 1.598 |
| phone_score | rmse | 0.352 | 0.314 | 0.306 | 0.305 | 0.303 |
| phone_mispron_t1.0 | macro_f1 | 0.574 | 0.661 | 0.680 | 0.681 | 0.654 |
| l2_phone_error | macro_f1 | 0.403 | 0.523 | 0.559 | n/a | 0.577 |
| l2_word_error | macro_f1 | 0.615 | 0.716 | 0.721 | n/a | 0.720 |

RMSE: lower is better. F1 (macro): higher is better. Intervals for B, F, FT-base, MT-full come from `lo`/`hi` where stored.

### 4b. H1 contrast B vs FT-base (T2): `results/tables/midterm/us71_pairs.csv` (delta = second system minus first, e.g. FT-base minus B; checked against section 4a: 1.071 - 1.212 = -0.141, so a negative RMSE delta means FT-base is better), unadjusted p

| task | delta [95% CI], p | verdict |
|---|---|---|
| sent_accuracy | -0.142 [-0.202, -0.080] p=0.000 | better |
| sent_fluency | -0.087 [-0.133, -0.048] p=0.000 | better |
| sent_prosodic | -0.095 [-0.152, -0.045] p=0.000 | better |
| sent_total | -0.114 [-0.179, -0.058] p=0.000 | better |
| word_accuracy | -0.089 [-0.116, -0.063] p=0.000 | better |
| phone_score | -0.046 [-0.055, -0.037] p=0.000 | better |
| phone_mispron_t1.0 | +0.106 [+0.083, +0.125] p=0.000 | better |
| l2_phone_error | +0.156 [+0.126, +0.186] p=0.000 | better |
| l2_word_error | +0.105 [+0.086, +0.122] p=0.000 | better |

### 4c. H2 contrast FT-base vs MT-GN15 (T2/T3): same file, unadjusted p

| task | delta [95% CI], p | verdict |
|---|---|---|
| sent_accuracy | -0.008 [-0.025, +0.012] p=0.428 | no significant change |
| sent_fluency | +0.010 [-0.008, +0.028] p=0.284 | no significant change |
| sent_prosodic | +0.008 [-0.012, +0.027] p=0.448 | no significant change |
| sent_total | -0.005 [-0.024, +0.016] p=0.656 | no significant change |
| word_accuracy | +0.009 [-0.025, +0.042] p=0.556 | no significant change |
| phone_score | -0.001 [-0.006, +0.003] p=0.652 | no significant change |
| phone_mispron_t1.0 | +0.001 [-0.012, +0.012] p=0.896 | no significant change |

### 4d. Other sources

| id | content | file | columns |
|---|---|---|---|
| N5 | Single-task vs multi-task, candidates and pass/fail | `results/tables/multitask/us63_candidates.csv`, `us63_heads.csv` | `target_test`, `target_vs_st`, `d_vs_st*`, `verdict_vs_st` |
| N6 | Gradient shares (negative transfer diagnosis) | `results/tables/multitask/us62_grads.csv`, `us62_transfer.csv` | `share`, `dominance`, `align_with_rest` |
| N7 | Child/teen vs adult gap | `results/tables/generalization/us81_age_gap.csv`, `us81_gap_change.csv` | `adverse_gap`, `lo`, `hi`, `p_raw`, `p_holm` |
| N8 | Ablation chain B to F to FT to MT, by cause | `results/tables/generalization/us82_ablation.csv`, `us82_ablation_l2.csv` | `adult_delta`, `child_delta`, `delta_gap`, `p_holm` |
| N9 | Human ceiling (leave-one-out agreement) | `results/tables/generalization/us82_human_ceiling.csv` | `human_loo_r` |
| N10 | US 8.3 negative result (final test, threshold reference) | `results/tables/fix/us83_final_test.csv`, `us83_threshold_reference.csv` | `gap_delta`, `gap_lo`, `gap_hi`, `gap_p`; `gap`, `child/teen_recall` |
| N11 | Serving parity (saved vs live) | `results/tables/serving/parity_seed0.csv` | `n`, `max_abs_diff`, `mean_abs_diff`, `pass` |
| N12 | Alignment sensitivity | `results/tables/serving/align_sensitivity.csv` | `max_boundary_ms`, `d_word_mean`, `d_phone_mean`, `flags_changed` |
| N13 | Latency | prose only (section 2, item 3) | none yet |
| N14 | Data: sizes and imbalance | `results/tables/eda/so762_imbalance_summary.csv`, `l2arctic_imbalance_summary.csv` | `n`, `majority_share`, `minority_share` |
| N15 | Weakness ledger and before/after | `results/tables/baseline/us33_before_after.csv`, `results/tables/finetune/us53_variants.csv`, `us63_candidates.csv`, `us83_final_test.csv` | per case |

## 5. Figures (all drawn by `report_final`, from the files above)

F1 ladder with intervals (4a). F2 forest of paired deltas (4b, 4c). F3 single vs multi-task per head with GradNorm (N5). F4 child/teen vs adult gap and per-L1 results (N7, `us81_slices.csv`). F5 ablation chain (N8). F6 before/after per weakness case (N15). F7 gradient shares (N6). F8 system diagram (hand-drawn, no numbers). F9 app screenshot (real app, no numbers).

## 6. Open items from this iteration

- Interval for MT-GN15: recompute from bundles (proposed) or show as a point. **Needs your OK.**
- Latency: time it again into a CSV (proposed, 10 minutes on the Mac) or quote the doc.
- O8: whether MFCC baseline fits were saved (Demo C only). No `.pkl` or `.joblib` files found anywhere in the repo, so baseline results exist only as predictions. Demo C likely cut unless a pickle exists.
- Sign convention is confirmed by hand for RMSE tasks (delta = b minus a); the script must also handle F1 tasks, where a positive delta is better.
