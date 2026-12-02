# Deep Learning for Multi-Level ESL Pronunciation Assessment and Feedback

Course project (Track 2, machine learning). It asks whether pretrained speech models can score a non-native English learner at three levels at once (sentence, word, phone), and builds a local demo app that returns that feedback for a recorded sentence.

**Status:** results frozen (`results-freeze-v2`), demo frozen (`demo-v1.1`). No model work is planned.

## What the project found

1. **Pretrained speech representations beat handcrafted features on every task.** A fine-tuned WavLM encoder improves on the MFCC baseline on all nine tasks, and all nine differences survive Holm correction (family H1, 9 tasks). The table below gives the numbers.
2. **One shared encoder matches seven separate ones.** The multi-task model with GradNorm loss balancing (**MT-GN15**, the model of record) is not distinguishable from the single-task models on any of the seven SpeechOcean762 heads (family H2, 7 tasks, no significant difference), at one seventh of the encoder cost. Without GradNorm, the mispronounced-phone head is significantly worse.
3. **Generalization is uneven.** Child/teen speakers score worse than adults on mispronounced-phone detection, a gap that survives correction. A fix was tried and failed; this is reported as a negative result (casebook case 6).
4. **Word and phone feedback is weaker than sentence feedback.** On 12 held-out learner recordings, sentence totals track the expert scores. Word and phone feedback does not follow the experts' low scores closely. Planted pronunciation errors are clearly detected for one of six substitutions. See `docs/us92_no_participants.md`.
5. **Sprint 11 improved word and phone scoring offline, and tuned the demo's flags.** A context-aware head that also reads a phoneme recognizer's output (the *composite*) raises word-accuracy PCC from 0.462 to 0.575 (paired difference +0.113 [+0.086, +0.141], significant after Holm correction) and mispronunciation macro-F1 from 0.681 to 0.717; its phone-score gain is not significant. Against GOPT's published numbers its intervals contain GOPT's value on both heads, so the verdict is *not distinguishable*, not *better*. It is **not served** in the demo. Choosing the flag threshold and the word cut by F2 instead of the defaults raised test F2 for phone flags from 0.339 to 0.461 and for the word "needs practice" band from 0.094 to 0.529; both are served. Two attempts at the low-score compression problem (calibration maps, a concordance loss) and two alignment-warning ideas were tested under pre-declared rules and not adopted (casebook cases 7 and 8).

### Results on the held-out test speakers

Test-set values for the best model at each stage. B = MFCC baseline, F = frozen WavLM, FT-base = fine-tuned WavLM (one model per task), then the multi-task model. The last column is the improvement of FT-base over B as a share of B's value, all significant after Holm correction. Intervals and p-values are in `results/final/tables/t1_ladder.csv` and `t2_headline.csv`.

| Task                        | Metric                      | B     | F     | FT-base | Multi-task      | Improvement B to FT-base |
| --------------------------- | --------------------------- | ----- | ----- | ------- | --------------- | ------------------------ |
| Sentence accuracy           | RMSE (lower is better)      | 1.212 | 1.113 | 1.071   | 1.063 (MT-GN15) | 11.7 %                   |
| Sentence fluency            | RMSE (lower is better)      | 0.957 | 0.915 | 0.870   | 0.880 (MT-GN15) | 9.1 %                    |
| Sentence prosody            | RMSE (lower is better)      | 0.997 | 0.901 | 0.902   | 0.910 (MT-GN15) | 9.5 %                    |
| Sentence total              | RMSE (lower is better)      | 1.180 | 1.114 | 1.066   | 1.061 (MT-GN15) | 9.7 %                    |
| Word accuracy               | RMSE (lower is better)      | 1.687 | 1.633 | 1.598   | 1.607 (MT-GN15) | 5.3 %                    |
| Phone score                 | RMSE (lower is better)      | 0.352 | 0.314 | 0.306   | 0.305 (MT-GN15) | 12.9 %                   |
| Mispronounced phone (SO762) | macro-F1 (higher is better) | 0.574 | 0.661 | 0.680   | 0.681 (MT-GN15) | 18.5 %                   |
| Phone error (L2-ARCTIC)     | macro-F1 (higher is better) | 0.403 | 0.523 | 0.559   | 0.577 (MT-full) | 38.7 %                   |
| Word error (L2-ARCTIC)      | macro-F1 (higher is better) | 0.615 | 0.716 | 0.721   | 0.720 (MT-full) | 17.1 %                   |

### The same models by Pearson correlation (PCC)

GOPT reports PCC, so the table below uses it. B, F, FT-base and MT-GN15 are from `results/final/tables/t7_external.csv`; the composite is from `t8_word_phone_heads.csv`. GOPT is a published mean over five seeds on Librispeech-pretrained features, not our run. The composite row is a post-hoc candidate evaluated once on the test speakers; its sentence heads are MT-GN15's.

| Task | B | F | FT-base | MT-GN15 | Composite (offline) | GOPT (published) |
| --- | --- | --- | --- | --- | --- | --- |
| Sentence accuracy | 0.617 | 0.691 | 0.725 | 0.729 | as MT-GN15 | 0.714 |
| Sentence fluency | 0.747 | 0.767 | 0.794 | 0.788 | as MT-GN15 | 0.753 |
| Sentence prosody | 0.728 | 0.780 | 0.791 | 0.778 | as MT-GN15 | 0.760 |
| Sentence total | 0.651 | 0.696 | 0.732 | 0.739 | as MT-GN15 | 0.742 |
| Word accuracy | 0.343 | 0.415 | 0.477 | 0.462 | 0.575 | 0.533 |
| Phone score | 0.307 | 0.533 | 0.567 | 0.563 | 0.583 | 0.612 |

Every number in the tables, the casebook and the evaluation documents is read from a source table by `results/final/numbers.json` and re-checked by an independent script (`docs/numbers_audit.md`).

### Comparison with published results

The closest published system is GOPT (Gong et al., ICASSP 2022, [paper](https://arxiv.org/abs/2205.03432)), a transformer over alignment-based pronunciation features that also scores several aspects at several levels at once. Both are evaluated on the official SpeechOcean762 test split: the paper's 2,500 utterances, 15,967 words and 47,369 phones are the same items this project scores (checked in `results/final/tables/t7_external_compare.csv`). Only the paper's Librispeech row is used; its other rows use a proprietary acoustic model that the paper says cannot be compared directly. The published values were read from the paper's Table 1 on 2026-11-29, and `results/tables/external/gopt_published.csv` keeps the verbatim row.

| Task | Metric | This model (MT-GN15), 95% interval | GOPT, mean ± SD over 5 seeds | Verdict |
| --- | --- | --- | --- | --- |
| Sentence accuracy | PCC | 0.729 [0.664, 0.773] | 0.714 ± 0.004 | not distinguishable |
| Sentence fluency | PCC | 0.788 [0.712, 0.845] | 0.753 ± 0.008 | not distinguishable |
| Sentence prosody | PCC | 0.778 [0.704, 0.836] | 0.760 ± 0.006 | not distinguishable |
| Sentence total | PCC | 0.739 [0.672, 0.792] | 0.742 ± 0.005 | not distinguishable |
| Word accuracy | PCC | 0.462 [0.390, 0.513] | 0.533 ± 0.004 | GOPT better |
| Phone score | PCC | 0.563 [0.510, 0.607] | 0.612 ± 0.003 | GOPT better |
| Phone score | MSE (lower is better) | 0.093 [0.064, 0.122] | 0.085 ± 0.001 | not distinguishable |

- **Sentence level:** not distinguishable from GOPT. The point estimates are higher on accuracy, fluency and prosody and slightly lower on the total, all inside our interval. The MFCC baseline already reaches 0.747 on sentence fluency, close to GOPT's 0.753, so the sentence scores are not where the systems differ most.
- **Word and phone level (MT-GN15, the served model):** GOPT is clearly ahead (word accuracy 0.462 against 0.533, phone score 0.563 against 0.612). On phone-score MSE the two are not distinguishable, so the phone-level gap shows up in correlation, not clearly in squared error.
- **Sprint 11 composite (offline, not served):** word accuracy PCC 0.575 [0.508, 0.625] against GOPT's 0.533, and phone score PCC 0.583 [0.528, 0.627] against 0.612. In both rows GOPT's value lies inside our interval, so the verdict is *not distinguishable*; the project does not claim to beat GOPT. Table T7/T8 in `results/final/tables/`.
- **How to read it:** the comparison is conservative and unpaired. GOPT's predictions are not available, so no paired test is possible; our interval reflects the finite set of test speakers, GOPT's spread reflects five training seeds, and our predictions are a 3-seed average. A verdict of "not distinguishable" is not a claim of equal performance. The rule is in `src/evaluation/report_external.py`; the figure is `results/final/figures/f8_external.png`.

## The demo

A FastAPI backend and a React front end. You pick one of 16 fixed sentences, record yourself, and get sentence scores, a word timeline and phone-level flags. Word and phone feedback needs a live forced alignment (Montreal Forced Aligner), so recordings that do not match the sentence are rejected instead of scored. Scores are estimates, not a grade, and the interface says so.

Optional extras in the demo (details in `docs/us91_backend.md`): a *compare with baseline* checkbox shows the MFCC baseline's scores next to the model's at all three levels; a sensitivity slider moves the phone-flag threshold; and, when the backend is started with `ESL_HEARD=1`, flagged phones may show a note such as "may have sounded like /iy/" from a separate phoneme recognizer. The recognizer note is informational only: it never changes a score or a flag. The flag threshold and the word "needs practice" cut are the Sprint 11 operating points, not the defaults.

**For the video (demo mode).** `DATA_ROOT=<dataset folder> ESL_DEMO=1 ./run_backend.sh` adds a *Held-out replay* tab: it scores the 12 held-out test recordings live, plots each against the experts' score next to the baseline, and opens any clip with the experts' word and sound scores beside the model's. Every result also gets a waveform where selecting a word plays it, and a switch between the Sprint 11 and Sprint 9 feedback rules on the same recording. Details in `docs/us91_frontend.md`.

Two limits to know before relying on it (details in `docs/model_card.md`):

- Word and phone feedback is approximate. Alignment shifts can move it, and about 1 recording in 30 aligns badly (one 30-clip check). When alignment goes wrong without failing outright, the app still returns normal-looking scores with no warning; one such clip is documented in `docs/us92_no_participants.md`, section 3.2.
- The app does not check what was said. A recording of a different sentence still gets scores, but a rough check of the alignment adds a notice for most such clips (about 9 in 10 of the test clips; about 1 in 10 correct recordings also gets it, mostly weaker speakers). It does not catch shifted alignments. Details in `docs/us92_no_participants.md`, section 3.4.
- A substituted sound is often not flagged. In a live check, "dis" for "this" was not flagged on the first sound by the model or named by the recognizer; the flag is a screen, not a detector of every substitution (casebook cases 1 and 9).
- No audio is stored. Audio lives in memory and a temporary folder that is deleted after each request.

## Quick start

Everything needs the conda environment (`environment.yml`: Python 3.10, ffmpeg, Montreal Forced Aligner). Full instructions, including what runs without a GPU or the datasets, are in `docs/REPRODUCE.md`.

```bash
conda env create -f environment.yml && conda activate esl-pronunciation

# 1. Tests (no datasets, weights or GPU needed for most of them)
pytest -q

# 2. Regenerate the final tables, figures and number registry from the saved result tables
python -m src.evaluation.report_final
python -m src.evaluation.render_casebook
python -m src.evaluation.audit_numbers          # independent check, exits 1 on any mismatch

# 3. Run the demo (needs the serving checkpoint, see "Model weights")
#    macOS only, once: conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE
#    then: conda deactivate && conda activate esl-pronunciation   (see "Environment notes")
./run_backend.sh                                 # http://127.0.0.1:8000, docs at /docs
cd app/web && npm install && npm run dev        # http://127.0.0.1:5173, use Chrome
```

## Model weights

The served checkpoint (`mt63_gradnorm_a15`, seed 0, about 190 MB) is not in the repository. Weights link: <https://drive.google.com/file/d/1gYxIzkYkNfnWxdVL_UGfzVXHzJejg5Zt/view?usp=sharing>. Download it from Google Drive (open the link in a browser and use Download; Drive may show a virus-scan notice for large files, which is normal) to
`results/models/multitask/mt63_gradnorm_a15/so762/fold0_seed0.pt`, or point `ESL_CHECKPOINT` at it. Size 193,244,363 bytes; check it with `shasum -a 256 fold0_seed0.pt`, which should print `991b76a8700bf1779aa0618b70bc01716695f45233eed875d0ff6cebb438e3c2`. The pretrained WavLM encoder (`microsoft/wavlm-base-plus`) downloads from the Hugging Face hub on first use.

## Data

SpeechOcean762 (CC BY 4.0) and L2-ARCTIC (CC BY-NC 4.0, non-commercial) are not redistributed. Acquisition and licences are in `data/README.md`. The served model was trained on SpeechOcean762 only; L2-ARCTIC results come from a separate multi-task model with its own encoder.

## Repository map

| Path                                            | Contents                                                                                                  |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `src/preprocessing`, `src/data`, `src/features` | Audio standardising, speaker-independent splits, alignment, labels, MFCC / prosody / encoder features     |
| `src/models`                                    | Baselines, frozen heads, fine-tuning, multi-task model and GradNorm, US 8.3 fix candidates                |
| `src/evaluation`                                | Metrics, per-sprint reports, `report_final`, casebook renderer, independent audit                         |
| `src/serving`                                   | Backend: audio preparation, MFA alignment, model, API; held-out replay and planted-error checks           |
| `app/web`                                       | React front end                                                                                           |
| `configs`                                       | Every training and protocol setting; pre-declared rules are in the comments                               |
| `results/tables`, `results/analysis`            | Saved result tables and prediction bundles the reports read                                               |
| `results/final`                                 | Final tables (`tables/`), figures (`figures/`), `numbers.json`                                            |
| `docs`                                          | Methodology, reproduction guide, model card, casebook, evaluation and per-sprint write-ups                |
| `scripts/lab`                                   | Training and lab job scripts (`run_*.sh`, Sprint 11 jobs); the demo launcher `run_backend.sh` stays in the root |
| `tests`                                         | Test suite (backend tests use fakes; the integration test runs only when MFA and the weights are present) |

## Documentation

- `docs/methodology.md`: data, splits, models, training, evaluation and the rules fixed in advance.
- `docs/REPRODUCE.md`: which command reproduces which claim, and what needs a GPU or the datasets.
- `docs/model_card.md`: intended use, limits, subgroup results, licences and ethics.
- `docs/weakness_fix_casebook.md`: nine weaknesses, what was tried, and what worked, did not work or stays open.
- `docs/us92_no_participants.md`: the two real-input checks that replace a user study (no participants were recruited).
- `docs/numbers_audit.md`: result of the independent numbers audit.

## Environment notes

On macOS with conda, a duplicate OpenMP runtime can crash numpy and torch (`OMP: Error #15`). Fix: `conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE`, then re-activate the environment. Experiment runs were tracked with Weights & Biases (project `esl-pronunciation-assessment`); it is only needed to retrain.
