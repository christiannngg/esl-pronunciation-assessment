# Reproducing the results

Three levels, from cheapest to most expensive. Only level 1 is needed to check every number in the README, the casebook and the video.

| Level                                     | Needs                                                                                        | What it reproduces                                               |
| ----------------------------------------- | -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| 1. From saved tables                      | Laptop, conda environment, nothing else                                                      | Final tables, figures, number registry, casebook, audit, tests   |
| 2. The demo and the two real-input checks | Level 1 plus MFA, ffmpeg, the serving checkpoint; Check 1 also needs the SpeechOcean762 data | The running app, Check 1, Check 2, parity, alignment sensitivity |
| 3. Retraining                             | GPU (lab scripts), both datasets, the Sprint 3 to 8 outputs                                  | Every model in the ladder                                        |

## Setup

```bash
conda env create -f environment.yml
conda activate esl-pronunciation
```

`environment.yml` installs Python 3.10, ffmpeg and the Montreal Forced Aligner through conda and the Python packages through pip. `requirements.txt` has the same pins for Colab. The front end needs Node and `npm` (`app/web`).

**macOS: do this once before running the demo or anything that imports torch.** A fresh environment aborts with `OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized` (conda's numpy and scikit-learn and the torch wheel each bundle an OpenMP runtime). Run `conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE`, then `conda deactivate && conda activate esl-pronunciation`. The setting is documented by the OpenMP runtime as an unsupported workaround; it has been used throughout this project without problems, but it is the reason a fresh clone fails until it is set. Linux and Colab were not affected.

## Level 1: claim to command

| Claim                                                                          | Command                                                                                                                                                                                                                | Output                                                                                               |
| ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Test suite passes                                                              | `pytest -q`                                                                                                                                                                                                            | Backend tests use fakes. The serving integration test is skipped when MFA or the weights are missing |
| Ladder B, F, FT-base, MT, paired comparisons, Holm-corrected headline families | `python -m src.evaluation.report_final`                                                                                                                                                                                | `results/final/tables/t1_ladder.csv`, `t2_headline.csv`, `t2_exploratory.csv`                        |
| Multi-task against seven single-task models, GradNorm effect                   | same command                                                                                                                                                                                                           | `t3_multitask.csv`, figure `f3_multitask`                                                            |
| Child/teen and adult gaps, ablation chain                                      | same command                                                                                                                                                                                                           | `t4_age_gap.csv`, `t4_ablation.csv`, figures `f4`, `f5`                                              |
| Weakness before/after, gradient shares                                         | same command                                                                                                                                                                                                           | `t5_weakness.csv`, figures `f6`, `f7`                                                                |
| Serving parity and alignment sensitivity tables                                | same command                                                                                                                                                                                                           | `t6_parity.csv`, `t6_align_summary.csv`                                                              |
| Every reported number has a source                                             | same command (`--no-fig` skips figures)                                                                                                                                                                                | `results/final/numbers.json`                                                                         |
| Casebook text and numbers                                                      | `python -m src.evaluation.render_casebook`                                                                                                                                                                             | `docs/weakness_fix_casebook.md` (a lint rejects hand-typed decimals)                                 |
| Composite's own interval for the GOPT comparison (US 11.9) | `python -m src.evaluation.s11_composite_own` | `results/tables/s11/us115_*` prediction bundles (saved in the repository) |
| Sprint 11 tables T8 to T10 and figures F8 to F10 (heads against GOPT, decisions, maps) | `python -m src.evaluation.report_final` (calls `report_sprint11`) | `us119_composite_own.csv` from the line above |
| US 11.2 operating points (phone flag, word band) | `python -m src.evaluation.s11_operating_points` | Saved validation and test scores |
| US 11.3 calibration maps (negative result) | `python -m src.evaluation.s11_calibration` | Saved validation scores |
| US 11.4 recognizer fusion, alignment and planted-read evaluations | `python -m src.evaluation.s11_phone_recognizer_eval` and the neighbouring `s11_phone_recognizer_*` modules; GPU runs in `scripts/lab/s11_us114_*.sh` | Recognizer outputs saved in `results/tables/s11/`; re-running needs the recognizer and a GPU |
| US 11.5 context head screen and test, US 11.6 CCC screen | `python -m src.evaluation.s11_ctx_screen`, `s11_ctx_test` (refuses a second test look without `--force`), `s11_ccc_screen`; training in `scripts/lab/s11_us115*.sh`, `s11_us116.sh` | Level 3 for training; the screens read saved tables |
| Baseline comparison, "heard as" display and sensitivity slider in the demo | `./run_backend.sh` with `ESL_HEARD=1` for the recognizer; front end as in Level 2; build the baseline bundle once with `python -m src.models.baseline_serving_fit` | The 29 MB baseline bundle is not in the repository (git-ignored); the recognizer downloads about 1.2 GB on first use |
| Baseline serving parity and per-component timing | `pytest -q tests/test_baseline_parity.py`; `python -m src.serving.time_us117 --n 8 --only <component>` | On macOS set `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1` |
| Independent check of all of the above                                          | `python -m src.evaluation.audit_numbers`                                                                                                                                                                               | Prints a report and exits 1 on any mismatch; the committed result is `docs/numbers_audit.md`         |
| Earlier sprint tables                                                          | `python -m src.evaluation.report_us33` (and `report_us43`, `report_us51`, `report_us53`, `report_us61`, `report_us62`, `report_us63`, `report_us71`, `report_us71_pairs`, `report_us81`, `report_us82`, `report_us83`) | `results/tables/**`                                                                                  |

These modules read saved prediction bundles in `results/analysis/` and tables in `results/tables/`; they use numpy, pandas and matplotlib only. The bootstrap is seeded (500 resamples, seed 0), so reruns reproduce the committed values.

## Level 2: the demo and the real-input checks

### Serving checkpoint

The checkpoint is not in git. Get `fold0_seed0.pt` from the weights link in the README and put it at

```txt
results/models/multitask/mt63_gradnorm_a15/so762/fold0_seed0.pt
```

or set `ESL_CHECKPOINT=/path/to/fold0_seed0.pt`. The file is 193,244,363 bytes with SHA-256 `991b76a8700bf1779aa0618b70bc01716695f45233eed875d0ff6cebb438e3c2` (`shasum -a 256 fold0_seed0.pt` on macOS, `sha256sum` on Linux). `serving/stats.json` (committed) holds the normalisation constants the checkpoint does not store. Without the checkpoint the model cannot load. `python -m src.serving.inspect_checkpoint` checks a downloaded checkpoint against `serving/stats.json` (layout only).

### One-time downloads

```bash
mfa model download acoustic english_us_arpa
python -c "from transformers import WavLMModel; WavLMModel.from_pretrained('microsoft/wavlm-base-plus')"
```

`run_backend.sh` sets `HF_HUB_OFFLINE=1`, so the encoder must be in the Hugging Face cache before the first start. The encoder is fetched from the default branch (`revision: null` in `configs/frozen.yaml`); if the hub copy changes, results could in principle differ slightly, and this has not been tested.

### Run

```bash
./run_backend.sh                        # http://127.0.0.1:8000  (docs at /docs, health at /health)
cd app/web && npm install && npm run dev   # http://127.0.0.1:5173
```

Use Chrome. The backend only accepts the origins `http://127.0.0.1:5173` and `http://localhost:5173`, so keep the port fixed. Latency is about 4 seconds per recording, almost all of it alignment.

Front-end tests: `npm test` (unit) and `npm run test:e2e` (browser smoke test with a fake microphone and a mocked backend; it does not prove the scores are right).

### MFA dictionary cache warning

MFA caches a pronunciation dictionary by file name (stem). Two different prompt banks that both write `prompts.dict` clash: every token becomes unknown and the TextGrid has the wrong word count, so every clip fails with `alignment_failed`. If you edit `serving/prompts.json`, delete `serving/work/` (or use a new work directory with `ESL_WORK_DIR`) before the next run. The replay script avoids this by naming its dictionary after a hash of its contents.

### Real-input checks

| Check                    | Commands                                                                                                                                                                   | Needs                                                                                                                                                                       |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Check 1, held-out replay | `python -m src.serving.heldout_replay select`, then `run`, and `run --failure-example`                                                                                     | `select` needs only pandas; `run` needs the full serving environment and the SpeechOcean762 audio under `data/processed`                                                    |
| Check 2, planted errors  | `python -m src.serving.planted_check sheet`, `devices`, `record --dir <folder>`, `run --dir <folder>`                                                                      | Serving environment and a microphone. The recordings are the author's own voice and are not committed; the committed result is `results/tables/serving/planted_results.csv` |
| Parity                   | `python -m src.serving.parity`                                                                                                                                             | Serving environment, the SpeechOcean762 data and the prediction files from training                                                                                         |
| Alignment sensitivity    | `python -m src.serving.time_mfa --n 30 --keep results/tables/serving/mfa_live`, then `python -m src.serving.align_sensitivity --align-dir results/tables/serving/mfa_live` | MFA, the data, the checkpoint                                                                                                                                               |

Both checks, their rules and the deviations from the plan are documented in `docs/us92_no_participants.md`. Check 2 is one speaker, one microphone and one day; rerunning it with a different speaker gives a different result, not a reproduction.

## Level 3: retraining

Scripts live in the repository root; each has a header listing its commands. They were run on the school GPU cluster or the local Mac with the lab account and are resumable (finished jobs are skipped).

| Stage                                          | Script                                                                                                                                   |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Preprocessing and splits                       | `python -m src.preprocessing.pipeline {audio,splits,mfa-prep,mfa-run,ingest}` (needs the datasets and `DATA_ROOT`, see `data/README.md`) |
| Frozen encoders (Sprint 4)                     | `scripts/lab/run_43_local.sh`, `scripts/lab/run_43_layers.sh`                                                                                                    |
| Fine-tuning (Sprint 5)                         | `scripts/lab/run_51_local.sh`, `scripts/lab/run_52_local.sh`, `scripts/lab/run_53_local.sh`                                                                                  |
| Multi-task models (Sprint 6)                   | `scripts/lab/run_61_local.sh`, `scripts/lab/run_62_local.sh`, `scripts/lab/run_63_local.sh`; the served model is `bash scripts/lab/run_63_local.sh train gradnorm_a15`                   |
| Generalization fix (Sprint 8, negative result) | `scripts/lab/run_83_lab.sh` (a Slurm job script, for example `sbatch --gres=gpu:1 -c 8 --mem=32G -t 04:00:00 scripts/lab/run_83_lab.sh cv all`)                  |
| Export serving constants                       | `python -m src.serving.export_stats` (needs the Sprint 3 feature tables)                                                                 |

Training is not bit-for-bit reproducible across GPUs and bf16 autocast; expect differences of the size of the seed-to-seed spread (validation RMSE differs by about 0.01 to 0.02 between seeds). The reported numbers are the committed ones.

## Fresh-clone check (2026-11-28) and what is still unverified

Done on the author's Mac, in a second folder cloned from the repository, following only the README and this guide. It found four problems, all fixed:

1. `environment.yml` did not install `python-multipart` and `httpx`, so ten API tests failed in a conda-only environment.
2. The committed number registry lacked the four Check 2 entries (613 instead of 617); the independent audit passed anyway, so it now also checks that every group of entries is complete.
3. The macOS OpenMP step was only at the bottom of the README; it is now in the quick start.
4. A missing serving checkpoint produced a bare traceback; it now names the path and the fix.

After the fixes the clone passed `pytest` (only the skipped tests, which need the weights, MFA or the datasets), regenerated the final tables and the casebook, passed the audit (617 entries, 0 failures), started the backend, answered `/health` and recorded a clip in the front end in Chrome.

Not verified:

- A run on a different machine. The clone shared the author's home folder, so the MFA acoustic model and the Hugging Face cache were already present; downloading them from scratch (the two commands under "One-time downloads") was not tested.
- Retraining from scratch: the lab account ends on Dec 12, so the checkpoints, prediction bundles and tables were copied off it instead. The Sprint 8 jobs ran on the lab only.
