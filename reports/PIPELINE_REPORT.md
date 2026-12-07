# NeuroTone v2 pipeline: results and caveats

Run order: `build_manifest` -> `audio_audit` -> `features` -> `validate_extractor` -> `evaluate` -> `legacy_uci_grouped` -> `calibrate_and_train` -> `predict_audio` (all `python -m src.<name>` from the repo root, using `.venv`).

## 1. Data
- IPVS /a/: 99 recordings, 47 subjects (22 elderly HC, 25 PD). Young controls have no vowel recordings and are excluded. Age matches (50 vs 50); sex does not (55% vs 31% female).
- Phone /a/: 81 recordings, 81 subjects (41 HC, 40 PD), 8 kHz. Age confounded: HC 47.7 vs PD 66.5 (age alone gives AUC 0.86).
- Synthetic vowels: used only to validate the extractor. MSA/PSP not used.

## 2. Extractor validation (337 synthetic reference signals)
| feature | Pearson r | MAE | ref mean | ours mean |
|---|---|---|---|---|
| jitter % | 0.77 | 0.50 | 0.70 | 1.14 |
| shimmer % | 0.69 | 5.3 | 5.4 | 10.7 |
| HNR dB | 0.91 | 1.5 | 20.7 | 20.2 |
HNR tracks well. Jitter and shimmer rank-correlate but run about 2x high; the offset is a definition difference, not resampling (r unchanged at 8/16/22 kHz). Unit tests: pure tone gives near-zero jitter/shimmer and HNR above 25 dB.
Not reproduced: RPDE, D2, spread1/2 (UCI-specific). PPE and DFA are approximations.

## 3. Evaluation (subject-grouped, 10 seeds)
Within IPVS /a/ (subject-level AUC): core 0.90-0.93, core+nonlinear 0.92-0.96 (logreg 0.959, 95% CI 0.88-1.00), +MFCC no gain.

**But the result is confounded by recording setup:**
- A classifier using only recording-channel stats (sample rate, level, noise floor, SNR; no voice information) reaches subject AUC 0.91-0.97.
- IPVS PD files come from two setups (16 kHz noisy, noise floor about -36 dB; 44.1 kHz very clean). Healthy files are all 16 kHz at about -59 dB.
- On a noise-floor-matched subset the channel-only AUC is still 0.80-0.84, voice-only 0.93-0.94: inconclusive.
- HNR is higher in PD than in healthy in this corpus, opposite to clinical expectation.

**Cross-dataset (IPVS <-> phone): AUC 0.18-0.49, at or below chance.** Nothing learned on one corpus transfers to the other. The phone set also has an age confound.

Legacy UCI 195-row data, same models: recording-level CV AUC 0.95 (leaky) falls to 0.76 with subject-grouped CV; specificity at 0.5 falls from about 0.79 to 0.35-0.54. The README/paper figures (AUC 0.974, specificity 0.836) came from the leaky split.

## 4. Calibration and triage
Platt scaling cross-fitted by subject: Brier 0.068 -> 0.068 (no gain; logreg was already calibrated). Cut-points from subject-level OOF predictions (sens >= 0.90 for LOW, spec >= 0.90 for ELEVATED): LOW < 0.69 <= MODERATE < 0.74 <= ELEVATED. The moderate band is almost empty, so the model behaves as a binary classifier. These cut-points inherit the channel confound.

## 5. Bottom line
The pipeline is complete and leak-free, and the extractor is validated, but there is no evidence yet that the model detects Parkinson's from voice rather than recording conditions. Do not present v2 as a clinical result. Needs: NeuroVoz/mPower/MDVR-KCL (more speakers, matched channels), ideally recordings made on one device for both groups, and an age-matched phone cohort.
