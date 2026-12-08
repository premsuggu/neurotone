# TODO

The live task list for NeuroTone. **Keep this file up to date:** tick items when done (add the date), add new items as they come up, and log meaningful changes at the bottom. Context and findings live in `docs/report.md`; this file is only about what to do next.

_Last updated: 2026-12-08 (website redesign)_

**Legend:** `[ ]` to do · `[x]` done · **P1** do first · **P2** next · **P3** later · 🔒 blocked on someone or something outside the code

---

## Decisions needed
- [ ] **Ship the core-only model (no PPE/DFA)?** Recommended: yes. DFA is unvalidated, scale-dependent, concentrated in men, and does not replicate on the phone set; removing it costs about 0.03 AUC. (See report section 5.6.) *Needs your call, then retrain with `calibrate_and_train` and update the app.*
- [ ] Keep the tier wording "Low / Inconclusive / Elevated" in the app while the model is unvalidated, or soften it further?

---

## 1. Data (the real bottleneck) · P1
- [ ] 🔒 Request **NeuroVoz** access (data usage agreement on Zenodo; CC BY-NC-ND, non-commercial). Put files in `data/raw/neurovoz/`
- [ ] 🔒 Request **mPower** (Synapse), **MDVR-KCL** (check terms first) and **PC-GITA** (contact form at gita.udea.edu.co)
- [ ] Extend `build_manifest` / `features` to the new corpora once downloaded (speaker IDs, labels, matched tasks)
- [ ] P2: use the other Italian vowels (e, i, o, u) as extra training data (more recordings, same channel problem; keep grouping by speaker)
- [ ] P2: find an age-matched phone cohort, ideally one device for both groups
- [ ] P3: record a small matched-equipment pilot if a clinical partner is available

## 2. Validity checks (no new data needed) · P1
- [ ] **Sex-stratified evaluation** (train and score men and women separately) and a run **without the F0 features**: the model does not use sex, but F0 carries it and the PD group is about 69% male
- [ ] **Reduce channel effects** (loudness normalisation, band-limiting, noise handling) and re-run the channel-only control; the goal is to see whether any voice signal survives
- [ ] **Per-setup analysis** of the Italian PD files (16 kHz noisy vs 44.1 kHz clean) to see whether the voice signal survives within one setup
- [ ] P2: cross-check MFCCs against the means in the phone dataset's spreadsheet (computed by its authors with Parselmouth)
- [ ] P2: compare Praat features with openSMILE on the same files
- [ ] P2: validate PPE and DFA against reference implementations, or drop them; **save the analysis scripts into `src/`** (the DFA/ablation checks were run interactively and only the results are in the report)
- [ ] P3: find out why `nolds` DFA disagrees with ours
- [ ] P3: look for a real-voice ground truth for jitter/shimmer (explain the 2x offset against the synthetic reference)

## 3. Model · P2
- [ ] Nested cross-validation, so model selection and reporting use different data
- [ ] Re-choose triage cut-points on external data (current 0.69 / 0.74 inherit the channel confound; the Moderate band is nearly empty)
- [ ] Pretrained speech-embedding comparison track (wav2vec2 / WavLM + simple classifier) once there is more data, with the same grouped CV and the channel-only control
- [ ] P3: try a model that is robust to channel (domain adaptation, channel-invariant features)

## 4. App · P2
- [ ] Test on real phones and several browsers (mobile mic permissions, HTTPS is required off `localhost`)
- [ ] Privacy and consent text reviewed before showing it to anyone outside the team
- [ ] Server tests (API errors, size limits, bad files) and rate limiting
- [ ] Accessibility pass with a screen reader
- [ ] Get a **vector (SVG) or high-resolution PNG of the logo**: the current assets are cut from a 335 px JPEG and look soft above ~120 px on high-density screens
- [ ] Redeploy to Vercel after the redesign and check the link preview (Open Graph image) on WhatsApp / Slack / LinkedIn
- [ ] P3: if the site moves to a custom domain, update `og:url` and `og:image` in `app/static/index.html` (they point at neurotone-chi.vercel.app)
- [ ] P3: optional `Cache-Control: no-store` on `/api/analyze` and fully in-memory audio processing (no temp file)
- [ ] P3: decide hosting **only after** validity is shown; do not deploy before then
- [ ] P3: update the app model when the core-only decision is made

## 5. Docs and housekeeping · P3
- [ ] Review `docs/report.md` and regenerate `docs/report.pdf` (`python -m src.generate_report`) whenever results change
- [ ] Verify the background claims and citations if the clinical background is ever added back (references from the v1 manuscript were not verified and were dropped)
- [ ] Archive or remove the legacy v1 scripts and figures `visualizations/01` to `05` once no longer needed
- [ ] Add a `CITATION.cff` and per-dataset licence notes
- [ ] CI to run `pytest` and the evaluation
- [ ] Keep `requirements.txt` in step with the venv

---

## Done
- [x] 2026-11: Searched for open datasets; downloaded IPVS, phone /a/, synthetic vowels, UCI speech tables
- [x] 2026-11: Manifest with speaker IDs; audio audit (found the channel setups)
- [x] 2026-11: Praat feature extractor; validation against synthetic voices; unit tests
- [x] 2026-11: Speaker-grouped evaluation with bootstrap CIs, cross-dataset tests and channel / age / sex controls
- [x] 2026-11: Leak-free re-check of the original UCI table (AUC 0.95 to 0.76)
- [x] 2026-12: Calibration, triage cut-points, `predict_audio`
- [x] 2026-12: PPE/DFA ablation and DFA validation (three checks)
- [x] 2026-12: Web app, tested end to end in a real browser; captioned walkthrough video
- [x] 2026-12-08: Website redesign: logo and brand palette, new landing page (how it works, what we measure, privacy, FAQ), favicons and link-preview image, self-hosted font, dark mode, mobile fixes, 4 MB upload limit for Vercel
- [x] 2026-12-08: Documentation rewritten for v2; single report (`docs/report.md` and `.pdf`); research publication removed; this TODO added

---

## Changelog
- 2026-12-08: Website redesign (see Done). Brand assets generated from `logo.jpeg` into `app/static/img/`.
- 2026-12-08: Created. Removed `docs/research_publication.*`, `src/generate_publication_pdf.py`, `reports/PIPELINE_REPORT.md` and `reports/FEATURE_CHECKS.md`; all of their content now lives in `docs/report.md`.
