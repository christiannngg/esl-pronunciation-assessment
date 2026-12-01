# Model card: MT-GN15, multi-level ESL pronunciation scorer

## Model

- **Name:** MT-GN15 (multi-task, GradNorm alpha 1.5), seed 0 served in the demo. Seeds 0 to 2 exist.
- **Architecture:** one fine-tuned WavLM Base+ encoder (`microsoft/wavlm-base-plus`, 12 transformer layers) shared by seven heads. Each head reads its own softmax-weighted sum of the 13 hidden-state layers, pools over the utterance or over an aligned word or phone span, adds a few side features (durations, phone identity, position) and applies an MLP.
- **Outputs:** four sentence scores (accuracy, fluency, prosody, total; 0 to 10), a word accuracy score (0 to 10), a phone score (0 to 2) and a mispronounced-phone flag. Since Sprint 11 the served flag threshold (0.075) and the word "needs practice" cut (9.6) are chosen by F2 on validation (US 11.2), not the defaults of 0.5 and 5 used in earlier tables.
- **What is served and what is not:** the demo serves MT-GN15 only. Optional extras never change a score or flag: a comparison with the MFCC baseline (`?compare=baseline`) and, with `ESL_HEARD=1`, a note of what a separate phoneme recognizer heard on flagged phones. The Sprint 11 **composite** (context-aware word and phone heads with recognizer features, below) and the US 11.4 fusion were adopted by their rules but are **offline results and are not served**.
- **Input:** one recording (16 kHz mono after conversion, 0.8 to 20 seconds) and its known text. Word and phone spans come from forced alignment with the Montreal Forced Aligner (`english_us_arpa`). The model does not transcribe speech: it scores a known sentence.
- **Weights:** `fold0_seed0.pt` on Google Drive, <https://drive.google.com/file/d/1gYxIzkYkNfnWxdVL_UGfzVXHzJejg5Zt/view?usp=sharing> (SHA-256 in `docs/REPRODUCE.md`).
- **Size and cost:** about 190 MB checkpoint; CPU inference takes a fraction of a second, but alignment dominates the roughly four seconds per recording.

## Intended use

- Practice feedback for English learners reading one of 16 fixed sentences in the demo, and as a research artefact for the course project.
- Presented as estimates, never a grade. The interface says "might need practice" for flagged phones and labels words by rating band.

### Out of scope

- Grading, certification, admissions, hiring, visa or any decision about a person.
- Free speech or sentences outside the prompt bank (not tested).
- Speakers and conditions far from the training data: children (see below), speakers whose first language is not Mandarin (the served model has seen none), noisy rooms, phone-quality audio.
- Detecting the exact error a learner made. The model flags a phone as likely mispronounced; it does not say what was said instead.

## Training data

SpeechOcean762 (CC BY 4.0): training speakers from the official training split (106 speakers, 2,120 utterances) with 19 validation speakers (380 utterances); expert scores at sentence, word and phone level. Speakers are Mandarin first-language adults and children. The served model never saw L2-ARCTIC; that corpus (CC BY-NC 4.0) trained a separate model with its own encoder. Details: `docs/methodology.md`, `data/README.md`.

## Evaluation

All numbers are on held-out test speakers (125 speakers, 2,500 utterances for SpeechOcean762) with speaker-level bootstrap intervals; the full ladder with intervals is in `results/final/tables/t1_ladder.csv` and the README. Summary:

- Beats the MFCC baseline on all nine tasks, significant after Holm correction.
- Not distinguishable from seven separate fine-tuned models on the seven heads (Holm family H2).
- **Sprint 11 composite (offline only, post-hoc candidate, one test look):** word accuracy PCC 0.575 [0.508, 0.625] against 0.462 for MT-GN15; phone score PCC 0.583 [0.528, 0.627] against 0.563 (not significant); mispronunciation macro-F1 0.717 against 0.681. GOPT's published word PCC (0.533) and phone PCC (0.612) lie inside the composite's intervals, so the comparison is *not distinguishable*, and no claim of beating GOPT is made. GOPT is a published mean on Librispeech, an unpaired comparison.
- The served model reproduces the offline predictions closely on 40 test utterances (271 words, 831 phones): the mean absolute difference is at most 0.007 on every regression head and the mispronunciation flags agree on all 831 phones (`results/final/tables/t6_parity.csv`). One check failed its pre-set tolerance: for word accuracy the largest single difference is 0.115 against a limit of 0.10, with a mean difference of 0.006. The other heads are inside their limits.

**Operating points.** US 11.2 raised test F2 for the phone flag and for the word band over the defaults, both significant after Holm correction (family H4); table T9 and casebook case 1 have the values. The flag is tuned to recall, so more correct phones are flagged too.

### Real-input checks (descriptive, small)

`docs/us92_no_participants.md` holds the design, results and deviations.

- **12 held-out recordings, run through the live app.** Sentence totals track the expert scores (correlation 0.87, mean absolute error 0.72). Word accuracy is weaker (correlation 0.55). All nine words the experts scored below 7 got a model score of at least 6.1, and 2 of 13 expert-marked phone errors were flagged.
- **Planted errors (one speaker, 36 reads).** Only "this" read as "dis" is clearly detected (target-word accuracy falls by about 1.9 points). "very" and "three" move slightly; "think", "little" and "much" do not move. No planted phone and no normal phone was flagged (0 of 18 each). Controls are unaffected.
- **Different sentence read.** A recording of another sentence is still aligned and scored. A sentence-fit check on the alignment adds the notice `poor_sentence_fit` for most of these (0.946 of 147 validation alignments), and for 6 of 49 matched validation alignments (0.122); it did not fire on the failure clip below. See `docs/us92_no_participants.md`, section 3.4.
- **A failure clip.** One training-split utterance whose alignment goes wrong returns HTTP 200, no warning, and wrong word scores.

These are not a user study. No participants were recruited, and nothing here says how learners experience the feedback.

## Known limitations and subgroup results

| Limitation | Evidence |
| --- | --- |
| **Child/teen speakers are scored worse on mispronunciation detection.** Macro-F1 0.584 for child/teen against 0.709 for adults, a gap of 0.125 [0.083, 0.173], the only age gap that survives Holm correction across seven heads | Casebook case 6, `results/final/tables/t4_age_gap.csv`. A fix (loss reweighting, child-like augmentation) was tried and not adopted |
| **Low scores are predicted too high.** Words and phones that are really poor look better than they are; fine-tuning made it slightly worse | Casebook case 7. Open |
| **Alignment sensitivity.** In a 30-clip check, 41 of 500 phones moved by more than 100 ms between stored and live alignment, in 12 clips; one clip shifted by up to 980 ms. Sentence scores did not change | Casebook case 8, `t6_align_summary.csv` |
| **Silent wrong feedback when alignment is wrong without failing** | `docs/us92_no_participants.md` section 3.2 |
| **Mispronunciation flags are rare and imprecise** | Only 5 phones flagged across the 12 replayed recordings, 3 of them false positives against the experts |
| **A substituted sound is often neither flagged nor named.** In a live check, "dis" for "this" was not flagged on the first sound by MT-GN15, and the recognizer reported a vowel change but nothing for the first sound | Casebook cases 1 and 9; US 11.4 planted-read counts in `docs/sprint11_plan.md` |
| **The recognizer's "heard as" is a guess from a model trained on native speech.** It mismatches roughly one in ten correct phones, and is worded "may have sounded like" | `docs/sprint11_plan.md`, US 11.4 |
| **Low-score compression is still open.** Calibration maps and a concordance loss were tried and not adopted | Casebook case 7 |
| **One corpus, one first language** | The served model was trained on SpeechOcean762 only |
| **Planted-error test is one speaker** | Imitated errors are cleaner than real ones; no blinding |

## Ethics, privacy and licences

- **Audio:** the app keeps audio in memory and in a temporary folder that is deleted after each request. Nothing is logged or stored. The browser asks for microphone permission.
- **Participants:** none were recruited. The recordings in Check 2 are the author's own voice and are not committed; Check 1 uses SpeechOcean762 test recordings under the corpus licence.
- **Children:** SpeechOcean762 includes child and teen speakers. No new data from children was collected, and the interface should not be presented to children without a guardian and a privacy review.
- **Datasets:** SpeechOcean762 is CC BY 4.0 (attribution required). L2-ARCTIC is CC BY-NC 4.0 (non-commercial only); it did not train the served model, but any release of L2-ARCTIC-trained weights or tables carries that restriction.
- **Pretrained encoder:** `microsoft/wavlm-base-plus`. The Hugging Face page I could reach did not display a licence field, so I have **not verified** its licence. Check it before releasing the fine-tuned weights publicly.
- **Phoneme recognizer (optional, `ESL_HEARD=1`):** `facebook/wav2vec2-lv-60-espeak-cv-ft`, Apache-2.0 on its Hugging Face page (read 2026-12-01), fine-tuned by its authors on Common Voice for phonetic labels in multiple languages. It was not trained here; it is used to compute alignment scores and a "heard as" display, and it downloads on first use (about 1.2 GB). Its training data is native-speaker oriented, which is a reason to treat its output as a hint.
- **Aligner:** Montreal Forced Aligner and its `english_us_arpa` acoustic model; MFA models are distributed under CC BY 4.0 by default according to the MFA documentation, but I did not open this model's own card.
- **Code licence:** no licence file has been chosen for this repository.
- **Fairness:** performance differs by age group (above). Differences by first language beyond Mandarin were not measured for the served model.

## How to cite and contact

Course project for Track 2 (machine learning), by Chris. Cite the datasets as in `data/README.md`, WavLM (Chen et al., 2022), the Montreal Forced Aligner (McAuliffe et al., 2017) and GradNorm (Chen et al., 2018).
