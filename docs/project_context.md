# Project NeuroTone: context, decisions and checklist

A smartphone voice screening prototype for Parkinson's disease (sustained "aaah" → acoustic features → risk tier + advice). **Research prototype, not a medical device.**

_Last updated: 2026-12-08. Read this file first when resuming work._

## 1. Where we are in one paragraph
v1 trained on a 195-row pre-computed UCI table and reported AUC 0.974. That split leaked speakers (about 6 recordings per person landed on both sides of the split). v2 rebuilt the project from raw audio: open datasets, a Praat feature extractor validated against synthetic voices, subject-grouped evaluation with confound controls, calibration, a command-line scorer and a local web app. The corrected result is sobering: within the Italian data the model scores subject AUC 0.96, but a model using only recording-channel statistics scores 0.91–0.97, and nothing transfers to the phone dataset (AUC 0.18–0.49). There is no evidence yet that the model detects Parkinson's rather than recording conditions. The next step is better data, not a better algorithm.

## 2. Timeline
| Phase | What happened |
|---|---|
| v1 Phase 1–3 (Sep–Oct 2026) | UCI table (195 × 22), Random Forest and XGBoost baselines, SHAP figures, 3-tier triage, PDF report and manuscript (the manuscript has since been removed; the report was rewritten). All headline numbers used a leaky split. |
| v2 data (Nov 2026) | Searched for open datasets; downloaded IPVS, phone /a/, synthetic vowels, UCI speech tables (about 3.3 GB). Restricted corpora (NeuroVoz, mPower, MDVR-KCL, PC-GITA) still to be requested. |
| v2 pipeline (Nov–Dec 2026) | Manifest, audio audit, Praat extractor, extractor validation, grouped evaluation, legacy re-check, calibration and thresholds, `predict_audio`. |
| v2 follow-ups | DFA/PPE ablation and validation; sex-as-feature clarification; web app; walkthrough video; documentation consolidated into one report (`docs/report.md`/`.pdf`) plus `TODO.md`. |

## 3. Key decisions and why
- **Group by speaker.** `subject_id` is parsed from folder and filename; every split uses `StratifiedGroupKFold`. (Repeat PD sessions are collapsed by folder name + age + sex.)
- **Exclude young healthy controls and synthetic/MSA/PSP data from training.** Young controls have no vowel files and would add an age shortcut; synthetic data is for extractor validation only.
- **Resample everything to 8 kHz and use the steady middle (≤ 3 s).** Harmonises the corpora and matches phone bandwidth. Tested: jitter/shimmer/HNR agreement with the reference is unchanged at 8/16/22 kHz.
- **Praat (parselmouth) for features;** pitch range set by sex (male 75–300, female 100–500 Hz). Sex is not a model input.
- **Logistic regression as the shipped model.** LR and RF tied (subject AUC 0.959), XGBoost 0.918; differences are within the CIs. LR is simplest, already calibrated and readable. Selection used the reported CV (slightly optimistic).
- **Triage cut-points from out-of-fold predictions only** (sensitivity ≥ 0.90 for Low; specificity ≥ 0.90 for Elevated) → 0.69 / 0.74. The inconclusive band is nearly empty.
- **App never shows a "normal range"** and says the score is not a probability of having Parkinson's, because jitter/shimmer run about 2× high and the model is unvalidated.
- **Raw PCM capture in the browser** with echo cancellation, noise suppression and auto-gain off.

## 4. Findings to remember
1. **Leakage:** UCI table, split by person: AUC 0.95 → 0.76 (XGBoost; LR 0.90 → 0.76, RF 0.95 → 0.76); specificity at 0.5 drops from about 0.79 to 0.35–0.54.
2. **Channel confound:** Italian PD files come from two setups (16 kHz noisy about −36 dB; 44.1 kHz clean about −85 dB); healthy files 16 kHz about −59 dB. Channel-only model: AUC 0.91–0.97. Noise-floor-matched subset: channel 0.80–0.84, voice 0.93–0.94 (inconclusive). HNR is higher in PD than healthy in this corpus, the opposite of the clinical expectation.
3. **No transfer:** Italian → phone and phone → Italian AUC 0.18–0.49 for every model and feature set.
4. **Phone set age confound:** PD mean age 66.5 vs HC 47.7; age alone AUC 0.86.
5. **Extractor:** HNR r = 0.91 (MAE 1.5 dB); jitter r = 0.77 and shimmer r = 0.69 but both about 2× high versus the synthetic reference; unit tests pass.
6. **DFA/PPE:** DFA is the strongest single feature (coef 1.58; alone 0.913 AUC) but is my approximation, scale-dependent, concentrated in men, and does not replicate on the phone set (HC 0.152 vs PD 0.133). Removing it costs ~0.03 AUC and does not change the transfer failure. PPE adds nothing. Details: `docs/report.md` section 5.6.
7. **Calibration:** Brier 0.068 → 0.068 (no gain). Subject-level tiers on OOF data: Elevated 20 PD / 1 healthy; Low 2 PD / 21 healthy; Moderate 3 PD / 0 healthy.
8. **Sex:** not an input, but F0 features encode it, and the PD group is about 69% male. Not yet tested directly.
9. A Parkinson's phone recording scored Low (2.7–5%) in the app, consistent with the failed transfer.

## 5. Artifacts
| Path | What |
|---|---|
| `data/processed/manifest.csv`, `audio_audit.csv`, `features.csv` | Per-recording metadata, audio stats, features |
| `models/neurotone_v2.joblib` | Final model + Platt calibrator + thresholds + feature list |
| `reports/eval_results.csv`, `oof_predictions.csv`, `calibration.json`, `extractor_validation.csv`, `legacy_uci_grouped.csv` | Raw outputs |
| `visualizations/06_v2_evaluation.png` | Current results figure (01–05 are legacy v1) |
| `docs/report.md` / `docs/report.pdf` | The technical report: the project's single report, with all methods, results and the PPE/DFA analysis |
| `TODO.md` | The live task list |
| `docs/neurotone_app_walkthrough.mp4` | Captioned demo of the real app |

## 6. Environment notes
- Python 3.12 venv in `.venv` (gitignored); `requirements.txt` is pinned from it (core, app, docs and optional-analysis groups). The old conda/3.10 setup and `xgboost<2` pin are obsolete.
- Run modules with `python -m src.<name>` from the repo root (the feature extractor uses a process pool and needs importable modules).
- The demo-video recorder needs Edge and `playwright` (no browser download).

## 7. Checklist
Moved to **[`TODO.md`](../TODO.md)**, which is the single, continuously updated task list.

## 8. Open questions
- Is any of the signal real? The channel-only control says we cannot tell yet.
- Which restricted corpora will actually be granted, and with what licence terms (NeuroVoz forbids commercial use)?
- Should the product tier language ("Low / Inconclusive / Elevated") stay while the model is unvalidated?
