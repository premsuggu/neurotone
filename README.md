# Project NeuroTone

> **A smartphone-compatible voice screening prototype for Parkinson's disease: from raw audio to a plain-language result.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Research prototype](https://img.shields.io/badge/Status-Research%20prototype-orange.svg)]()
[![Not a medical device](https://img.shields.io/badge/Medical%20device-No-red.svg)]()

> **Read this first.** NeuroTone is a research prototype. It is **not** a medical device and does **not** diagnose anything. The current model separates the two groups in its own training corpus, but a control model that never hears a voice does just as well, and nothing the model learned carries over to a second dataset (see [Results](#2-results-the-honest-version)). Do not use its output for health decisions.

---

## 1. What it is

Say a steady "aaah" into a phone. NeuroTone measures how steady and clear the voice is (pitch wobble, loudness wobble, breathiness and a few related values) and compares the pattern with recordings of healthy people and people with Parkinson's disease. The app returns a tier (Low / Inconclusive / Elevated), a plain-language explanation and next steps.

The project has three parts:

| Part | What it does | Where |
|---|---|---|
| **Data and evaluation pipeline** | Downloads open datasets, extracts acoustic features from raw audio, and evaluates models with subject-grouped cross-validation and confound controls | `src/` |
| **Model** | Standardised logistic regression on 19 acoustic features, Platt-calibrated, with triage cut-points chosen from out-of-fold predictions | `models/neurotone_v2.joblib` |
| **Web app** | Record in the browser (or upload), get a result and recommendation; nothing is stored | `app/` |

A captioned walkthrough of the real app is in [`docs/neurotone_app_walkthrough.mp4`](docs/neurotone_app_walkthrough.mp4).

---

## 2. Results (the honest version)

The first version of this project (v1) trained on a pre-computed 195-row table and reported AUC 0.974 and specificity 0.836. Those numbers came from a split that put recordings of the same person in both training and test sets. v2 rebuilds everything from raw audio and fixes the evaluation. The corrected picture:

![v2 evaluation](visualizations/06_v2_evaluation.png)

| Check | Result | What it means |
|---|---|---|
| Within Italian data (47 speakers), grouped CV | Subject-level AUC **0.96** (95% CI 0.88–1.00) | Looks strong |
| **Control:** model using only recording-channel stats (sample rate, level, noise floor, SNR; no voice information) | AUC **0.91–0.97** | The strong result is confounded by recording setup |
| Noise-floor-matched subset (58 recordings, 38 speakers) | Voice 0.93–0.94, channel-only still 0.80–0.84 | Inconclusive |
| Train Italian → test phone, and the reverse | AUC **0.18–0.49** (chance or worse) | Nothing transfers between datasets |
| Phone set: age alone | AUC **0.86** | The phone PD group is about 19 years older (66.5 vs 47.7) |
| Original UCI table, same models, split by person | AUC 0.95 → **0.76**; specificity 0.79 → 0.47 (XGBoost) | The v1 claims were inflated by the leak |

Extractor accuracy against synthetic reference voices (337 signals): HNR r = 0.91 (MAE 1.5 dB); jitter r = 0.77 and shimmer r = 0.69, but both run about 2× higher than the reference. See the full [technical report](docs/report.pdf) (source: [`docs/report.md`](docs/report.md)) for details, including the PPE/DFA analysis.

**Bottom line:** the pipeline is complete, leak-free and validated, but there is no evidence yet that the model detects Parkinson's from voice rather than from recording conditions. It needs more speakers, matched recording equipment and age-matched controls.

---

## 3. Pipeline

```text
Open datasets ─► Manifest ─► Audio audit ─► Feature extraction ─► Extractor validation
                                                   │
                                                   ▼
 Triage tier ◄─ Calibration ◄─ Model fit ◄─ Grouped evaluation + confound controls
      ▲
      └── predict_audio.py / web app: any .wav → features → score → tier
```

| Step | Script (`python -m src.<name>`) | In → out |
|---|---|---|
| 1. Download | `download_datasets` | Public URLs → `data/raw/…` (about 3.3 GB) |
| 2. Manifest | `build_manifest` | Audio files → `data/processed/manifest.csv` (one row per recording with `subject_id`, label, task, age, sex) |
| 3. Audit | `audio_audit` | Manifest → `audio_audit.csv` (sample rate, length, clipping, noise floor, SNR) |
| 4. Features | `features` | Audio → `features.csv`: resample to 8 kHz, keep the steady middle (≤ 3 s), Praat measures |
| 5. Validate extractor | `validate_extractor`, `pytest tests` | Synthetic voices → `reports/extractor_validation.csv` |
| 6. Evaluate | `evaluate` | Features → `reports/eval_results.csv` (grouped CV, 10 seeds, bootstrap CIs, cross-dataset, controls) |
| 7. Legacy re-check | `legacy_uci_grouped` | Original UCI table → leak-free comparison |
| 8. Calibrate and train | `calibrate_and_train` | OOF predictions → `models/neurotone_v2.joblib`, `reports/calibration.json` |
| 9. Score | `predict_audio recording.wav --sex F` | Audio → probability, tier, recommendation |
| 10. Figure | `plot_v2_results` | Reports → `visualizations/06_v2_evaluation.png` |

### Features (19 used by the model)
- **Praat standard (17):** F0 mean/std/min/max; jitter (local, absolute, RAP, PPQ5, DDP); shimmer (local, dB, APQ3, APQ5, APQ11, DDA); HNR; NHR.
- **Nonlinear (2, approximations):** PPE and a waveform DFA exponent. These are my own simplified versions, **not** the UCI features, and are unvalidated beyond the checks in the report (section 5.6). RPDE, D2 and spread1/2 are not reproduced.
- MFCC mean/std are extracted but not used by the shipped model.
- Sex is **not** a model input. It only sets the pitch search range (male 75–300 Hz, female 100–500 Hz). F0 features still carry sex information indirectly.

### Model
Standardised logistic regression trained on Italian elderly healthy controls vs Parkinson's /a/ recordings. Platt scaling (cross-fitted by subject; Brier 0.068 → 0.068, so no gain), then cut-points from subject-level out-of-fold predictions: Low < 0.69 ≤ Inconclusive < 0.74 ≤ Elevated. The inconclusive band is nearly empty, so the model acts as a yes/no classifier. The cut-points inherit the channel confound. Model choice: logistic regression and random forest tied (subject AUC 0.959), XGBoost 0.918; differences are inside the confidence intervals. The choice was made on the same cross-validation that is reported, so the figure is slightly optimistic.

---

## 4. Data

| Dataset | Content | Access | Used for |
|---|---|---|---|
| **IPVS** (Dimauro & Girardi, 2019) | 831 recordings; 99 sustained /a/ from 22 elderly healthy + 25 PD speakers (young controls have no vowels and are excluded) | Open, CC BY 4.0 | Training and grouped CV |
| **Phone /a/** (figshare 23849127) | 81 phone-recorded /a/ at 8 kHz, 41 HC + 40 PD, with age and sex | Open | Cross-dataset test |
| **Synthetic vowels** (Hlavnička et al., figshare 7628819) | 337 reference signals with known jitter, shimmer and HNR | Open | Extractor validation only |
| **UCI Parkinson's** (Little et al., 2007) | 195 rows of pre-computed features, 32 speaker IDs | Open | Legacy v1 and leak-free re-check |
| UCI Parkinson Speech (multiple recordings) | Feature tables only | Open | Downloaded, unused |
| **NeuroVoz** (Castilian Spanish) | 112 speakers, vowels, DDK, speech | **Restricted** (data usage agreement, CC BY-NC-ND) | Not yet obtained |
| mPower, MDVR-KCL, PC-GITA | Larger or phone-recorded corpora | **Restricted / on request** | Not yet obtained |

Findings from the audit that shape everything else: Italian PD files come from two recording setups (16 kHz noisy, noise floor about −36 dB; 44.1 kHz clean, about −85 dB), the healthy files are all 16 kHz at about −59 dB; the phone set is 8 kHz.

---

## 5. Web app

```bash
.venv/Scripts/python -m app.server      # then open http://127.0.0.1:5000
```

- 3-2-1 countdown, live waveform and level meter, auto-stop at 5 s; file upload as an alternative.
- Raw, uncompressed capture (the browser's echo cancellation, noise suppression and auto-gain are turned off, since they would smooth the very wobbles being measured). One second of room noise is kept before the vowel to judge background noise.
- Quality checks with friendly messages (too short, too quiet, clipped, no steady voice found, unreadable file).
- The result page shows the tier, a plain-language summary, a score bar, next steps and four explained measurements. It shows **no** "normal range", because our jitter and shimmer run about 2× high.
- Recordings are written to a temp file, analysed and deleted immediately. Nothing is stored.
- Local development server only; not deployed. Microphone access in browsers needs `localhost` or HTTPS.
- To re-record the walkthrough video: start the server, then `.venv/Scripts/python -m app.demo.make_walkthrough` (uses Edge via Playwright).

---

## 6. Repository layout

```text
neurotone/
├── app/                     # Web app (Flask server, static page, demo-video recorder)
├── data/
│   ├── raw/                 # Downloaded datasets (gitignored except the original UCI csv)
│   └── processed/           # manifest.csv, audio_audit.csv, features.csv, legacy uci_cleaned.csv
├── docs/
│   ├── project_context.md           # Decision log and findings to remember
│   ├── report.md                    # The technical report (source)
│   ├── report.pdf                   # The technical report (compiled; the project's only report)
│   └── neurotone_app_walkthrough.mp4
├── models/neurotone_v2.joblib
├── reports/                 # Raw evaluation outputs (CSV/JSON) behind the report
├── src/                     # v2 pipeline (see Pipeline) + legacy v1 scripts
├── tests/test_features.py
├── TODO.md                  # Live task list (keep updated)
├── visualizations/          # 06_v2_evaluation.png (current); 01–05 are legacy v1 figures
└── requirements.txt
```

**Legacy v1 (kept for history, do not cite its numbers):** `setup_dirs`, `download_uci`, `clean_uci_data`, `evaluation`, `train_rf`, `train_xgb`, `predict_risk` and `src/plotter/*`. They use the random recording-level split that leaks speakers; the SHAP and boxplot figures `visualizations/01–05` come from that pipeline.

---

## 7. Quickstart

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt       # Windows; use .venv/bin/python elsewhere

python src/download_datasets.py                  # about 3.3 GB, resumable
.venv/Scripts/python -m src.build_manifest
.venv/Scripts/python -m src.audio_audit
.venv/Scripts/python -m src.features
.venv/Scripts/python -m src.validate_extractor
.venv/Scripts/python -m src.evaluate
.venv/Scripts/python -m src.legacy_uci_grouped
.venv/Scripts/python -m src.calibrate_and_train
.venv/Scripts/python -m src.plot_v2_results
.venv/Scripts/python -m src.generate_report        # docs/report.md -> docs/report.pdf
.venv/Scripts/python -m pytest tests
.venv/Scripts/python -m src.predict_audio some_recording.wav --sex F
.venv/Scripts/python -m app.server
```

---

## 8. Known limitations

1. **Recording-channel confound** in the Italian data (see Results). The model may be partly detecting equipment and setup.
2. **No transfer** to the phone dataset, which also has an age confound.
3. **Small sample:** 47 speakers; wide confidence intervals; the PD group is about 69% male.
4. **Approximate features:** PPE and DFA are unvalidated; jitter and shimmer run about 2× high versus the synthetic reference.
5. **Model selection** used the same CV that is reported (slightly optimistic).
6. The legacy 195-row table has 32 speaker IDs, not 31; one of the v1 documents counted differently.
7. **Not a medical device.** No clinical validation, no regulatory review.

---

## 9. Roadmap and checklist

The live list is [`TODO.md`](TODO.md). Highest priority:

- [ ] Request access to NeuroVoz, mPower, MDVR-KCL and PC-GITA (matched channels, more speakers)
- [ ] Sex-stratified evaluation and a run without F0 features
- [ ] Decide whether the shipped model becomes core-only (no PPE/DFA)
- [ ] Reduce channel effects (normalisation) and re-run the channel-only control
- [ ] Cross-check MFCC and Praat features against independent implementations
- [ ] Test the app on real phones; privacy and consent text before any deployment

---

## 10. License and acknowledgements

- **License:** MIT (code). Datasets keep their own licences; NeuroVoz is CC BY-NC-ND and non-commercial.
- **Datasets:** Dimauro G., Girardi F. (2019) *Italian Parkinson's Voice and Speech*, IEEE DataPort, doi:10.21227/aw6b-tg17. Virmani T. et al., *Voice Samples for Patients with Parkinson's Disease and Healthy Controls*, figshare 23849127. Hlavnička J. et al., *Synthetic vowels of speakers with Parkinson's disease and Parkinsonism*, figshare 7628819. Little M. A., McSharry P. E., Roberts S. J., Costello D. A., Moroz I. M. (2007) *Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection*, BioMedical Engineering OnLine.
- **Tools:** Praat via parselmouth; scikit-learn; XGBoost; Flask.
