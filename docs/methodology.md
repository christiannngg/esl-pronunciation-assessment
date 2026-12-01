# Methodology

This document describes what was done and how choices were made. Numbers are not repeated here; they live in `results/final/` (tables, figures, `numbers.json`) and are checked by `docs/numbers_audit.md`. Settings live in `configs/`, where the rules fixed in advance are written in comments next to the settings they govern.

## 1. Research questions and claims

1. Do pretrained speech representations improve multi-level pronunciation assessment over handcrafted acoustic features?
2. Does sharing one encoder across levels (multi-task learning) match or improve separately trained models?
3. How well do the models generalize to unseen speakers, and where do they not?

The project does not claim a new accuracy record. Its contributions are a single-encoder multi-task model with a diagnosed and repaired negative transfer, a protocol that fixes decisions in advance and reports a negative result, and an end-to-end local demo with its alignment sensitivity measured and disclosed.

## 2. Data

| Corpus | Used for | Notes |
| --- | --- | --- |
| SpeechOcean762 (CC BY 4.0) | Seven heads: four sentence scores, word accuracy, phone score, mispronounced phone (phone score below 1.0) | 5,000 utterances, 250 speakers, expert scores at three levels. No timestamps are shipped; alignment was produced here with MFA 3.4.2 and the `english_us_arpa` model, one dictionary token per (word, canonical pronunciation) so the intended pronunciation is aligned |
| L2-ARCTIC (CC BY-NC 4.0) | Two heads: phone error type, word error | 24 speakers, 6 first languages; 3,599 manually annotated utterances |

Audio is converted to 16 kHz mono, DC removed, peak-normalised with a gain cap; silence is never trimmed (alignment and fluency cues depend on it). Details and checks: `docs/preprocessing_summary.md` and `docs/eda_summary.md`.

### Splits (speaker-independent everywhere)

- **SpeechOcean762:** the official train/test speaker split is kept (125 test speakers, 2,500 utterances). A validation set of 19 speakers is drawn from the official training speakers, stratified by age group and sex; among 200 seeded draws the one most similar to the remaining training speakers on the four sentence scores was kept, without looking at test.
- **L2-ARCTIC:** four speaker-grouped folds of six speakers (one per first language, three female and three male). For outer fold k, test is fold k, validation is fold (k+1) mod 4, training is the other two.
- L2-ARCTIC prompts overlap across speakers, so those results measure generalization to new speakers, not to new sentences.

The two corpora never share an encoder (different speakers, splits and label types). A nine-head joint model was considered and dropped (`docs/us61_multitask.md`).

## 3. Systems compared (the ladder)

| Label | System |
| --- | --- |
| B | Random-forest baselines on MFCC-based and prosody features; the feature set per task is in the `note` column of `results/tables/midterm/us71_systems.csv` |
| F | Frozen WavLM Base+ (`microsoft/wavlm-base-plus`), learned layer-weighted sum, small MLP head per task. wav2vec 2.0 and HuBERT were also screened |
| FT-base | The same encoder fine-tuned end to end, one model per task |
| MT-full | One shared fine-tuned encoder per corpus group, all heads trained together with fixed equal loss weights |
| MT-GN15 | MT-full with GradNorm loss balancing (restoring-force alpha 1.5), seven SpeechOcean762 heads. **The model of record, and the model the demo serves** |

## 4. Training recipe (`configs/finetune.yaml`, `configs/multitask.yaml`)

- Hidden states of layers 0 to 12 enter a softmax-weighted sum (one per head in the multi-task model); each head is an MLP with one hidden layer of 256 units, GELU and dropout 0.2.
- The convolutional front end is frozen; the transformer is fine-tuned. The head trains alone for the first epoch, then the encoder joins with linear warm-up and linear decay.
- Learning rates 1e-3 (heads), 2e-2 (layer weights), 3e-5 (encoder); weight decay 0.01; gradient clipping 1.0; bf16 autocast for the encoder; at most 15 epochs with early stopping (patience 4) on the validation metric.
- Classification uses balanced class weights in the loss. The served mispronunciation flag is P(class 1) > 0.5 on the seed-averaged probabilities (`serving/stats.json`); the evaluation reports apply the decision weights described in the Sprint 3 and 5 write-ups.
- Three seeds (0, 1, 2) on the SpeechOcean762 split; L2-ARCTIC is four folds, each with its seeds. Seed-averaged predictions are evaluated.
- Multi-task checkpoint: one per model, chosen on validation by the mean over heads of error relative to that head's error after the head-only epoch (scale free, no test data).
- GradNorm: head weights are learned with Adam (learning rate 0.025), smoothed training loss (EMA 0.9), weights floored and renormalised to mean 1.

## 5. Evaluation and statistics

- **Metrics:** RMSE for regression heads; macro-F1 for classification heads.
- **Uncertainty:** speaker-level paired bootstrap (500 resamples, seed 0, 95 % interval). Speakers, not utterances, are resampled, because utterances from one speaker are not independent. Paired comparisons use the same resampled speakers for both systems.
- **p-values:** the bootstrap resolves p to 1/500, so p = 0 is reported as "< 0.002".
- **Multiple comparisons:** headline families are declared in advance and Holm-corrected: H1 (baseline B against FT-base, nine tasks) and H2 (FT-base against MT-GN15, seven tasks). Sprint 11 adds H4 (the F2 operating points of US 11.2: phone flag and word band, two tests), H5 (US 11.3 calibration maps; screened on validation, no test look because none met the rule), H6 (US 11.4 fusion against MT-GN15 on mispronunciation macro-F1, one test) and H7 (US 11.5 composite against MT-GN15 on the three word and phone heads, size 7 including the sentence heads that are unchanged by construction and are not re-tested). The family size is fixed before the test is read. All other contrasts are labelled exploratory and keep their unadjusted verdicts.
- **Subgroups:** child/teen against adult speakers and per first language, reported with intervals; gaps are tested on the speaker bootstrap and Holm-corrected across the seven heads.

## 6. Rules fixed before looking at results

Selection, adoption and acceptance rules were written into the configuration before the jobs they govern were run, and selection uses validation data only. Test numbers are reported afterwards and never select. Examples: the stability targets of Sprint 5, the multi-task recipe screen (US 6.1), the diagnosis thresholds (US 6.2), the adoption rule for the loss-balancing candidates (US 6.3) and the cross-validated selection rule for the generalization fix (US 8.3).

### What the order of events was, stated honestly

- The US 6.1 test table was seen before the gradient diagnostics. The suspicion that the mispronounced-phone head suffered negative transfer comes from it. The thresholds for the diagnosis were set before any gradient number was seen.
- The idea of regrouping heads by level came from ablations that were read on test. Adoption of every candidate was decided on validation, and regrouping got no extra credit for having been seen first.
- A secondary adoption rule for the US 6.3 candidates was added at the start of that sprint, before any candidate ran, because the first rule was already met by the full model on validation.
- Five loss-balancing candidates were screened on 19 validation speakers, so the winner's validation advantage is optimistic. Every candidate is reported, not only the adopted one.
- The multi-task models were compared with single-task models trained with the same recipe.

### Rules added in Sprint 11

- **Operating points (US 11.2):** thresholds and bands are chosen by F2 (recall twice as important as precision, because the app words flags as "might need practice") on validation, then evaluated once on test with a paired speaker bootstrap. The default operating points are the reference.
- **Eligibility by validation, one test look:** a candidate (maps in US 11.3, CCC loss in US 11.6, fusion in US 11.4, context heads in US 11.5) is tested on the test speakers only if it meets its rule on validation, and then once. A candidate that does not meet its rule is reported from validation and not tested.
- **Post-hoc candidates are labelled:** the composite `ctxgop_wp` was chosen after other US 11.5 variants had been seen on validation; it is called post-hoc everywhere, its rule was written before its test predictions were read, and the other variants stay in the record.
- **Own interval for every headline number:** a model that is compared with a published result gets its own bootstrap interval (`src/evaluation/s11_composite_own.py`), because a paired difference against our own earlier model does not say where we stand against an outside number. A verdict against a published value is "better" only if the value lies outside our interval, and otherwise "not distinguishable".
- **Served is separate from adopted:** a result can be adopted by its rule and still not be served in the demo (US 11.4 fusion, US 11.5 composite). The model card says which is which.
- **Informational outputs cannot move scores:** the recognizer's "heard as" display and the baseline comparison never change a score, probability or flag (tested).

## 7. Weakness diagnosis and fixes

Each model sprint ended with a weakness memo (`docs/weakness_memo_s3.md` to `s8`) and a fix, tested against a rule written in advance. The nine cases, with symptom, measurement, diagnosis, fix, before/after and outcome, are in `docs/weakness_fix_casebook.md`. The pattern across them: fixes worked where the cause was a rule, a layer choice or a loss balance, and not where the cause is the data (child/teen speech, low scores).

## 8. Serving and the two real-input checks

- **Serving:** the browser records audio; the backend converts it with ffmpeg, aligns it to the chosen sentence with `mfa align_one`, extracts the same pooling spans and side features as training, and runs the model on CPU. The stored seed-0 checkpoint is served; parity with the offline predictions was checked on 40 test utterances, with tolerances fixed before the first run (all heads inside them except the largest single difference for word accuracy, 0.115 against a limit of 0.10) (`results/final/tables/t6_parity.csv`).
- **Alignment sensitivity:** 30 SpeechOcean762 utterances were scored twice, with the stored alignment and the live aligner (`results/final/tables/t6_align_summary.csv`).
- **Check 1 (held-out replay) and Check 2 (planted errors):** two checks on real inputs that replace a user study. The selection rule and substitution list were fixed before running. Both are descriptive: 12 recordings, and one speaker simulating errors. Neither says anything about how learners experience the feedback. Design, results and deviations: `docs/us92_no_participants.md`.

## 9. Limitations that shape how to read the results

- One headline corpus for the served model; speakers in SpeechOcean762 are Mandarin first-language speakers, so first-language generalization comes from L2-ARCTIC only.
- Test speakers are the official test split, scored once per decision stage; there is no second held-out test set.
- Alignment quality limits word and phone feedback; boundary accuracy of the SpeechOcean762 alignment was not verified against human boundaries.
- Low-score compression (word and phone scores near the bottom of the scale are predicted too high) is open.
- The child/teen gap in mispronunciation detection is documented, not fixed.
