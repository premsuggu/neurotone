# NeuroTone v2: Technical Report

**Project:** NeuroTone, a smartphone-compatible voice screening prototype for Parkinson's disease (PD)  
**Author:** Prem Suggu  
**Version:** v2 (rebuilt from raw audio), December 2026  
**Status:** Research prototype. Not a medical device, not a diagnosis, not peer reviewed.  

> **In one paragraph.** NeuroTone turns a recorded sustained "aaah" into acoustic measurements and a three-tier result with plain-language advice. v1 of the project reported ROC AUC 0.974 on a 195-recording table, but its cross-validation put recordings of the same speaker on both sides of the split. v2 rebuilds everything from raw audio with speaker-grouped evaluation and confound controls. The corrected picture: within the open Italian corpus the best models reach subject-level AUC 0.96, but a control model that only sees recording-channel statistics (no voice information) reaches 0.91 to 0.97, and nothing the models learn transfers to a second dataset (AUC 0.18 to 0.49). There is currently no evidence that the model detects Parkinson's from voice rather than from recording conditions. The next step is better data, not a better algorithm. The running task list is in `TODO.md`.

---

## 1. Background and objective

Voice and speech production depend on fine coordination of laryngeal, respiratory and articulatory muscles. In Parkinson's disease, degeneration of dopaminergic pathways affects this control, and changes in the voice (reduced loudness, monotone pitch, breathiness, small tremors in pitch and amplitude) are widely described in patients. That makes a sustained vowel an attractive, cheap and non-invasive candidate for screening, recordable on any phone.

Three acoustic ideas underlie the features used here:

| Physical effect | Measure | Meaning |
|---|---|---|
| Cycle-to-cycle pitch instability (micro-tremor) | Jitter | Small wobbles in pitch between consecutive vocal-fold vibrations |
| Cycle-to-cycle loudness instability, incomplete closure of the vocal folds | Shimmer | Small wobbles in amplitude |
| Turbulent airflow, breathiness | HNR / NHR | Ratio of clean tone to noise |
| Irregular, less predictable vibration | PPE, DFA (approximated here) | Nonlinear irregularity measures |

**Objective.** (1) Rebuild a PD voice-screening pipeline from raw audio on openly available data. (2) Evaluate it without speaker leakage. (3) Test whether its performance reflects the voice or the recording setup. (4) Package it as a usable app with honest messaging.

Clinical background claims from the v1 documents (for example the percentage of dopaminergic neurons lost before motor signs, or how many patients have voice impairment) were not re-verified in this revision and are deliberately not repeated here.

---

## 2. Summary of results

![Corrected evaluation: (A) within-corpus performance with controls, (B) cross-dataset transfer, (C) the leak in the original UCI table](../visualizations/06_v2_evaluation.png)

| Check | Result | What it means |
|---|---|---|
| Within Italian data (47 speakers), speaker-grouped CV | Subject-level AUC **0.96** (95% CI 0.88 to 1.00) | Looks strong |
| **Control:** recording-channel statistics only (sample rate, level, noise floor, SNR; no voice information) | AUC **0.91 to 0.97** | The strong result is confounded by recording setup |
| Noise-floor-matched subset (58 recordings, 38 speakers) | Voice 0.93 to 0.94; channel-only still 0.80 to 0.84 | Inconclusive |
| Train Italian, test phone; and the reverse | AUC **0.18 to 0.49** | Nothing transfers between datasets |
| Phone set: age alone | AUC **0.86** | The phone PD group is about 19 years older |
| Original UCI table, same models, split by person | AUC 0.95 to **0.76**; specificity 0.79 to 0.47 (XGBoost) | The v1 claims were inflated by the leak |
| Extractor vs synthetic reference (337 signals) | HNR r = 0.91; jitter r = 0.77 and shimmer r = 0.69 but about 2x too high | Pitch and noise measures are sound; absolute jitter/shimmer are not comparable to published norms |

---

## 3. Data

### 3.1 Corpora

| Corpus | Content | Access | Role |
|---|---|---|---|
| **IPVS** (Dimauro and Girardi, 2019) | 831 recordings of vowels, syllables and read text. 22 elderly healthy, 28 PD session folders (26 PD speakers by our identifier), 15 young healthy | Open, CC BY 4.0 | Training and grouped CV |
| **Phone /a/** (figshare 23849127) | 81 phone-recorded sustained /a/ at 8 kHz (41 healthy, 40 PD) with age and sex | Open | Cross-dataset test |
| **Synthetic vowels** (Hlavnicka et al., figshare 7628819) | 337 reference signals with known jitter, shimmer and HNR (also MSA and PSP groups) | Open | Extractor validation only |
| **UCI Parkinson's** (Little et al., 2007) | 195 rows of 22 pre-computed features; 32 speaker IDs recoverable from the `name` column | Open | Legacy v1 and leak-free re-check |
| UCI Parkinson Speech (multiple recordings) | Feature tables only | Open | Downloaded, unused |
| NeuroVoz (Castilian Spanish) | 112 speakers; vowels, DDK, speech | Restricted (data usage agreement; CC BY-NC-ND, non-commercial) | Not yet obtained |
| mPower, MDVR-KCL, PC-GITA | Larger or phone-recorded corpora | Restricted or on request | Not yet obtained |

Everything open is downloaded by `src/download_datasets.py` (about 3.3 GB, resumable).

### 3.2 Cohorts used for the /a/ model
IPVS has two sustained-/a/ recordings per session. Young controls have no vowel recordings and would add an age shortcut, so they are excluded. The /a/ set has **99 recordings: 44 from 22 elderly healthy speakers and 55 from 25 PD speakers**. Age is matched (49.9 vs 50.0 years); sex is not (55% vs 31% female; the PD group is about 69% male by recording). The phone set has one recording per participant; its PD group is older (66.5 vs 47.7 years) with 48% vs 61% female.

### 3.3 Audio audit
`src/audio_audit.py` measured sample rate, duration, clipping, level and noise floor per file. The recording conditions differ between groups:

| Group | Sample rate | n | Mean noise floor |
|---|---|---|---|
| IPVS elderly healthy | 16 kHz | 44 | about -59 dB |
| IPVS PD, setup A | 16 kHz | 35 | about -36 dB (noisy) |
| IPVS PD, setup B | 44.1 kHz | 20 | about -85 dB (clean) |
| Phone | 8 kHz | 81 | about -17 to -22 dB (continuous voicing, no silence to measure) |

This is the origin of the confound examined in section 5.3.

### 3.4 Speaker identity and leakage prevention
`src/build_manifest.py` writes one row per recording with a `subject_id` built from group, folder name, and the age and sex embedded in the filename. Repeat PD sessions are collapsed this way. An audio hash detects duplicate files (one duplicated read-text pair; no vowel files). **Every split in this study is grouped by `subject_id`.**

---

## 4. Methods

### 4.1 Feature extraction (`src/features.py`)
1. Load, mix to mono, resample to **8 kHz** (Praat low-pass resampling). This harmonises the corpora and matches phone bandwidth. Jitter, shimmer and HNR agreement with the reference is unchanged at 8, 16 and 22.05 kHz.
2. Find the longest voiced run with Praat's cross-correlation pitch tracker, trim 15% from each end to remove onset and offset, and keep at most **3 s** of the steady middle.
3. The pitch search range depends on the speaker's sex (male 75 to 300 Hz, female 100 to 500 Hz). **Sex is not a model input.** F0 statistics exclude frames outside 0.75 to 1.33 times the median to suppress octave errors.

**Seventeen standard Praat measures:** F0 mean, standard deviation, minimum and maximum; jitter (local, absolute, RAP, PPQ5, DDP); shimmer (local, dB, APQ3, APQ5, APQ11, DDA); mean harmonics-to-noise ratio (HNR) and its reciprocal (NHR).

**Two approximated nonlinear measures** (not the published UCI features):
- **PPE (approximate):** Praat pitch every 10 ms, converted to semitones relative to the speaker's median, AR(2) whitening by least squares, normalised entropy of the residual in a 30-bin histogram.
- **DFA (waveform exponent):** cumulative sum of the 3 s waveform, windows of 16 to 512 samples (2 to 64 ms), linear detrending in each window, slope of log fluctuation against log window size.

RPDE, D2 and spread1/2 are not reproduced. MFCC mean and standard deviation (12 coefficients) are extracted but not used by the shipped model. Extraction is parallel and cached to `data/processed/features.csv` (576 recordings, no failures).

### 4.2 Extractor validation (`src/validate_extractor.py`, `tests/test_features.py`)
Jitter (%), shimmer (%) and HNR were compared with the reference table of the 337 synthetic signals (Pearson, Spearman, mean absolute error). Resampling at 8, 16 and 22.05 kHz was also compared. Unit tests: a clean synthetic tone must give near-zero jitter and shimmer and HNR above 25 dB; adding perturbation and noise must raise jitter and lower HNR.

### 4.3 Models (`src/evaluate.py`)
Three classifiers on three feature sets (core 17; core + PPE + DFA = 19; plus MFCC = 43):
- Standardised **logistic regression** (C = 0.3, balanced class weights).
- **Random forest** (300 trees, minimum leaf 2, balanced subsample weights).
- **XGBoost** (150 trees, depth 2, learning rate 0.05, subsample 0.8, column sample 0.7, `scale_pos_weight` = negatives / positives).

The shipped model is the logistic regression on the 19 features.

### 4.4 Evaluation design
- **Grouped CV:** `StratifiedGroupKFold` (5 folds) by `subject_id`, repeated over **10 seeds**. We report recording-level AUC and **subject-level AUC** (mean probability per speaker). Confidence intervals come from 2,000 bootstrap resamples of speakers using the seed-averaged out-of-fold probabilities.
- **Cross-dataset:** train on IPVS and test on the phone set, and the reverse.
- **Controls:** (i) recording-channel statistics only (sample rate, RMS, noise floor, SNR; no voice information); (ii) noise floor alone; (iii) age and sex alone; (iv) a noise-floor-matched subset (noise floor between -70 and -30 dB; 58 recordings, 38 speakers).
- **Legacy re-check (`src/legacy_uci_grouped.py`):** the original UCI table evaluated with random recording-level folds versus folds grouped by the speaker identifier in `name`.

### 4.5 Calibration and triage (`src/calibrate_and_train.py`)
Platt scaling was cross-fitted by subject so the calibration itself is scored out of sample. Triage cut-points come from subject-level out-of-fold predictions only: the largest cut with sensitivity at least 0.90 (Low | Moderate) and the smallest with specificity at least 0.90 (Moderate | Elevated). The final model is then fitted on all data and saved with its calibrator, thresholds and feature list in `models/neurotone_v2.joblib`.

---

## 5. Results

### 5.1 Extractor validation
| Feature | Pearson r | Spearman | MAE | Reference mean | Our mean |
|---|---|---|---|---|---|
| Jitter (%) | 0.77 | 0.68 | 0.50 | 0.70 | 1.14 |
| Shimmer (%) | 0.69 | 0.78 | 5.3 | 5.4 | 10.7 |
| HNR (dB) | 0.91 | 0.93 | 1.5 | 20.7 | 20.2 |

HNR tracks the reference closely. Jitter and shimmer rank-correlate but run about twice as high; the offset is a definition difference, not a resampling artefact. The synthetic reference is ground truth for synthetic signals only; **we have no ground truth for real voices.** Unit tests pass.

### 5.2 Within-corpus performance (IPVS /a/, 47 speakers)
Subject-level AUC, mean over 10 seeds:

| Features | Logistic regression | Random forest | XGBoost |
|---|---|---|---|
| core (17) | 0.927 | 0.915 | 0.900 |
| core + PPE + DFA (19) | **0.959** (0.88 to 1.00) | **0.959** (0.91 to 1.00) | 0.918 (0.83 to 0.99) |
| + MFCC (43) | 0.954 | 0.951 | 0.899 |

Logistic regression and random forest tie; XGBoost is lower in every row. All differences are inside the confidence intervals, so no model is claimed to be better. Logistic regression was chosen for simplicity, calibration and readability. **The choice used the same CV that is reported, so the figure is slightly optimistic.**

### 5.3 Controls: is it the voice or the recording?
| Model (no voice information unless stated) | Subject-level AUC |
|---|---|
| Recording-channel statistics, random forest | **0.965** (0.92 to 1.00) |
| Recording-channel statistics, logistic regression | 0.907 |
| Noise floor only, random forest | 0.888 |
| Noise floor only, logistic regression | 0.647 |
| Age and sex, random forest | 0.565 (0.39 to 0.74) |
| Matched subset (58 recordings): channel-only | 0.80 to 0.84 |
| Matched subset (58 recordings): voice core + nonlinear | 0.93 to 0.94 |

A classifier that never receives any voice information separates the groups as well as the voice model, because Italian PD and healthy recordings were made under different conditions. On the noise-floor-matched subset voice features outperform channel features, but channel-only stays well above chance because level and SNR still differ, so the control is **inconclusive rather than reassuring**. In the Italian data HNR is higher in PD than in healthy speakers, opposite to the clinical expectation.

### 5.4 Cross-dataset transfer
Training on IPVS and testing on the phone set gave AUC 0.29 to 0.49; training on the phone set and testing on IPVS gave 0.18 to 0.38, across all models and feature sets (at or below chance). In the phone set, age alone gave AUC 0.86, so even a positive transfer result there would not be interpretable.

### 5.5 Correction of the original UCI result
Original 195-recording table (32 speakers), AUC from pooled out-of-fold predictions over 10 seeds; sensitivity and specificity at a 0.5 cut:

| Model | Random recording split (leaky): AUC / spec. | Split by speaker: AUC / spec. |
|---|---|---|
| Logistic regression | 0.90 / 0.78 | 0.76 / 0.54 |
| Random forest | 0.95 / 0.76 | 0.76 / 0.35 |
| XGBoost | 0.95 / 0.79 | 0.76 / 0.47 |

The v1 figures (AUC 0.974, sensitivity 0.952, specificity 0.836, and the claimed gain of 14.2 specificity points from class re-weighting) are **withdrawn**: they are not supported once speakers are kept apart. (v1 also counted 31 speakers; the speaker IDs in the file number 32.)

### 5.6 The approximated nonlinear features (PPE and DFA)
**Ablation** (logistic regression, subject-level AUC, 5 seeds):

| Features | Subject-level AUC (95% CI) |
|---|---|
| core (no PPE/DFA) | 0.927 (0.83 to 0.99) |
| core + PPE | 0.935 (0.85 to 0.99) |
| core + DFA | 0.963 (0.86 to 1.00) |
| core + PPE + DFA (shipped) | 0.959 (0.86 to 1.00) |
| PPE + DFA only | 0.896 (0.77 to 0.99) |
| PPE alone | 0.462 (chance) |
| DFA alone | 0.913 (0.79 to 0.99) |

**Importance.** Standardised coefficients: DFA 1.58, HNR 0.74, jitter PPQ5 0.60, shimmer APQ3 -0.44, shimmer DDA -0.44, NHR -0.40. Permutation importance (mean absolute change in predicted probability): DFA 0.234, HNR 0.078, shimmer APQ3 0.035. DFA is the strongest single feature, yet removing it costs only about 0.03 AUC because the standard features already reach 0.93.

**Three checks on DFA** (`n` = 180 /a/ recordings):

1. *Is it a proxy for pitch, loudness or sex?* Spearman with F0 -0.29, noise floor 0.23, SNR -0.28, age -0.20. After regressing out F0, level, noise floor, SNR and sex the group AUC is 0.912 (raw 0.926). By setup: healthy-16k 0.126, PD-16k 0.379, PD-44.1k 0.339, so PD is high in both PD setups. By sex and group: men PD 0.430 vs healthy 0.096; women PD 0.219 vs healthy 0.152, so the effect is concentrated in men (and the PD group is mostly male).
2. *Is the implementation correct?* Known signals: white noise 0.526 (expected 0.5) and brown noise 1.518 (expected 1.5); reference libraries `nolds` 0.511 / 1.498 and `antropy` 0.508 / 1.500. On the real recordings it agrees closely with `antropy` (Spearman 0.94, Pearson 0.92) but disagrees with `nolds` (Spearman 0.67 with identical window sizes, 0.33 with its defaults; cause not investigated). The absolute value depends strongly on the window range: group means (healthy vs PD) are 0.37 vs 0.98 with windows of 16 to 64 samples and 0.006 vs 0.016 with 128 to 1024. Every variant separates the Italian groups (AUC 0.79 to 0.93), so the separation is not a quirk of the implementation.
3. *Does removing DFA change the transfer failure?* No:

| Features | Within-Italian subject AUC | Italian to phone | Phone to Italian |
|---|---|---|---|
| core | 0.927 | 0.45 | 0.32 |
| core + PPE | 0.935 | 0.46 | 0.35 |
| core + DFA | 0.963 | 0.49 | 0.22 |
| core + PPE + DFA (shipped) | 0.959 | 0.49 | 0.24 |

**Replication.** In the phone set DFA does not separate the groups (healthy 0.152 vs PD 0.133).

**Conclusions.** DFA is computed correctly as a generic DFA but is scale-dependent and is not the UCI feature, so it should be described as a "waveform DFA exponent (2 to 64 ms windows)". It separates groups inside the Italian data, is not explained by pitch, level, noise or sex under linear adjustment, but does not replicate in the phone set and is concentrated in men. It is not the cause of the failed transfer. PPE adds nothing. The recommendation is to treat the core-only model as primary and keep PPE and DFA exploratory; **switching the shipped model to core-only has not been done.**

### 5.7 Calibration and triage
Platt scaling left the Brier score unchanged (0.068 to 0.068), so the logistic regression was already well calibrated. The cut-points were **0.69 and 0.74**, so the Moderate band is nearly empty and the model acts as a binary classifier. On subject-level out-of-fold predictions (47 speakers):

| Tier | PD speakers | Healthy speakers |
|---|---|---|
| Elevated | 20 | 1 |
| Moderate | 3 | 0 |
| Low | 2 | 21 |

These cut-points inherit the channel confound. A Parkinson's recording from the phone set scored Low (about 3 to 5%) in the app, consistent with the failed transfer.

### 5.8 Sex as a variable
Sex is not an input to the model. It only sets the pitch search range in the extractor. F0 statistics nevertheless carry sex information indirectly, and the PD group is about 69% male. The age-and-sex-only control gave AUC 0.50 to 0.57 within the Italian data. **A sex-stratified evaluation and a run without the F0 features have not yet been done.**

---

## 6. System

### 6.1 Command-line scorer
`python -m src.predict_audio recording.wav --sex F` runs extraction, the model, calibration and tiering and prints the probability, tier and recommendation.

### 6.2 Web app (`app/`)
`python -m app.server` starts a local Flask server (http://127.0.0.1:5000). Flow: intro, get ready (checklist and voice-pitch choice), 3-2-1 countdown with live waveform and level meter and auto-stop at 5 s (or file upload), review and playback, analysis, result.

Design choices:
- **Raw PCM capture.** The browser's echo cancellation, noise suppression and auto-gain are turned off because they would smooth the very wobbles being measured. One second of room noise is kept before the vowel to judge background noise.
- **Quality messages:** too short, too quiet, clipped, background noise, no steady voice found, unreadable file.
- **Result page:** tier badge (Low / Inconclusive / Elevated), plain-language summary, a score bar, tier-specific next steps, and four explained measurements (pitch, jitter, shimmer, HNR). **No "normal range" is shown**, because our jitter and shimmer run about twice the reference. The score is described as how closely the pattern matches the reference group, "not the chance that you have Parkinson's".
- **Privacy:** recordings are written to a temporary file, analysed, and deleted; nothing is stored.
- **Banner and limits text** state that it is a research prototype and name the main limitations.

The app was exercised end to end in a real browser (Edge via Playwright) with a real recording from the public dataset fed in as the microphone, and recorded as `docs/neurotone_app_walkthrough.mp4` (`app/demo/make_walkthrough.py` regenerates it). The two demo recordings were the first sustained /a/ of each group in dataset order and **were in the model's training data**, so the video shows how the app works, not how accurate it is. The app is a local development server only; it is not deployed and has not been tested on real phones.

---

## 7. Limitations

1. **Recording-channel confound** in the Italian data: the model may be partly detecting equipment and setup.
2. **No transfer** to the phone dataset, which also has an age confound (PD about 19 years older).
3. **Small sample:** 47 speakers, wide confidence intervals, PD group about 69% male.
4. **Approximate features:** PPE and DFA are unvalidated beyond section 5.6; jitter and shimmer run about 2x high against the synthetic reference; no real-voice ground truth for the extractor.
5. **Model selection** used the same CV that is reported (slightly optimistic); the triage cut-points were chosen on the same out-of-fold predictions they describe.
6. **Sex-stratified analysis** and an analysis without F0 features have not been run.
7. **Not a medical device:** no clinical validation, no regulatory review, no real-world device testing.

A pretrained speech-embedding or end-to-end audio model is a reasonable comparison once more data exists. With 47 speakers and a recording-channel confound, it would likely learn the channel faster than hand-built features do and would be harder to audit. This has not been tested.

---

## 8. What is needed next
The open data cannot show that the model detects PD rather than recording conditions. What is needed: more speakers, recordings made on matched equipment for both groups, age-matched controls, and independent cross-checks of the feature extractor. The prioritised, continuously updated list is in **`TODO.md`**.

---

## 9. Reproducibility

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
python src/download_datasets.py
.venv/Scripts/python -m src.build_manifest
.venv/Scripts/python -m src.audio_audit
.venv/Scripts/python -m src.features
.venv/Scripts/python -m src.validate_extractor
.venv/Scripts/python -m src.evaluate
.venv/Scripts/python -m src.legacy_uci_grouped
.venv/Scripts/python -m src.calibrate_and_train
.venv/Scripts/python -m src.plot_v2_results
.venv/Scripts/python -m src.generate_report
.venv/Scripts/python -m pytest tests
```

| Artifact | Path |
|---|---|
| Per-recording metadata, audio stats, features | `data/processed/manifest.csv`, `audio_audit.csv`, `features.csv` |
| Final model, calibrator, thresholds | `models/neurotone_v2.joblib` |
| Raw evaluation outputs | `reports/eval_results.csv`, `oof_predictions.csv`, `calibration.json`, `extractor_validation.csv`, `legacy_uci_grouped.csv` |
| Results figure | `visualizations/06_v2_evaluation.png` |
| Report | `docs/report.md` (source) and `docs/report.pdf` |

---

## Appendix A. What v1 claimed and why it was withdrawn

v1 used the pre-computed 195 x 22 UCI table and reported, for XGBoost with 5-fold stratified CV, ROC AUC 0.9738, sensitivity 0.9524, specificity 0.8356 and about 92.3% accuracy (random forest baseline: AUC 0.9622, sensitivity 0.9522, specificity 0.6933). Two problems:
1. **Leakage.** The table holds about six recordings per person. Splitting at the recording level put the same person's voice in both the training and test folds, so models could recognise the person. With folds grouped by speaker the same models score AUC 0.76 (section 5.5).
2. **No raw audio.** Features were pre-computed by other software, so there was no way to score a new recording or check feature accuracy.

The v1 code (`setup_dirs`, `download_uci`, `clean_uci_data`, `evaluation`, `train_rf`, `train_xgb`, `predict_risk`, and `src/plotter/*`) and its figures `visualizations/01` to `05` (SHAP summary, feature importance, case studies, ROC panel, boxplots) remain in the repository for history only and should not be cited.

---

## References

1. Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A., & Moroz, I. M. (2007). *Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection.* BioMedical Engineering OnLine, 6(1), 23.
2. Boersma, P., & Weenink, D. *Praat: doing phonetics by computer.* University of Amsterdam. (Used through the parselmouth interface.)
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system.* Proceedings of the 22nd ACM SIGKDD, 785 to 794.
4. Dimauro, G., & Girardi, F. (2019). *Italian Parkinson's Voice and Speech.* IEEE DataPort. doi:10.21227/aw6b-tg17.
5. Virmani, T., Iyer, A., Larson-Prior, L., et al. (2023). *Voice Samples for Patients with Parkinson's Disease and Healthy Controls.* figshare, article 23849127.
6. Hlavnicka, J., Cmejla, R., Klempir, J., Ruzicka, E., & Rusz, J. (2019). *Synthetic vowels of speakers with Parkinson's disease and Parkinsonism.* figshare, article 7628819.
7. Hugging Face mirror of IPVS (user `birgermoell`): `birgermoell/Italian_Parkinsons_Voice_and_Speech`. This is the download source used by `src/download_datasets.py`; the original is on IEEE DataPort (reference 4).
