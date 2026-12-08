"""NeuroTone web app (local dev server).

Run from the repo root:  .venv/Scripts/python -m app.server   ->  http://127.0.0.1:5000

POST /api/analyze  (multipart: audio=<file>, sex=M|F)  ->  JSON result.
Recordings are written to a temp file, analysed and deleted immediately; nothing is stored.
"""
import mimetypes
import os
import pathlib
import tempfile

import joblib
import numpy as np
import soundfile as sf
from flask import Flask, jsonify, request, send_from_directory

from src.features import extract_features

BASE = pathlib.Path(__file__).parent.parent
STATIC = pathlib.Path(__file__).parent / "static"
MODEL_PATH = BASE / "models" / "neurotone_v2.joblib"

mimetypes.add_type("font/woff2", ".woff2")  # not in every platform's default table

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB

_artifact = None


def artifact():
    global _artifact
    if _artifact is None:
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


TIERS = {
    "LOW": dict(
        label="Low",
        headline="Your voice looks steady",
        summary="The steadiness and clarity of this recording are in line with the healthy voices the model learned from.",
        steps=[
            "No action needed based on this recording alone.",
            "If you have symptoms such as tremor, stiffness or slowness, mention them to a doctor regardless of this result.",
            "Re-check once a year, or sooner if you notice changes in your voice.",
        ],
    ),
    "MODERATE": dict(
        label="Inconclusive",
        headline="This recording is inconclusive",
        summary="Some measures sit between the healthy and Parkinson's reference groups. A single recording can be affected by tiredness, a cold or a noisy room.",
        steps=[
            "Record again in 3–5 days, in a quiet room, at about the same time of day.",
            "Rest your voice and avoid recording while ill or very tired.",
            "If results stay inconclusive, consider talking to a doctor.",
        ],
    ),
    "ELEVATED": dict(
        label="Elevated",
        headline="Your voice shows patterns worth checking",
        summary="Several measures of this recording resemble the Parkinson's reference group. This is not a diagnosis. Many other things can cause the same patterns.",
        steps=[
            "Consider booking a visit with a GP or neurologist and show them this result.",
            "Record again in a quiet room to see whether the pattern repeats.",
            "Note any other changes you have noticed: tremor, handwriting, balance, sleep, or a quieter voice.",
        ],
    ),
}


def read_audio(path):
    """Read any soundfile-supported file -> (mono float32 array, sample rate)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def quality_report(x, sr):
    """Return (blocking_error | None, list of non-blocking warnings, stats)."""
    dur = len(x) / sr
    peak = float(np.abs(x).max()) if len(x) else 0.0
    clip = float((np.abs(x) >= 0.999).mean()) if len(x) else 0.0
    frame = int(0.025 * sr)
    n = len(x) // max(frame, 1)
    rms = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) if n else np.array([0.0])
    floor_db = float(20 * np.log10(np.percentile(rms, 10) + 1e-9))
    loud_db = float(20 * np.log10(np.percentile(rms, 90) + 1e-9))
    warnings = []
    if dur < 2.0:
        return "That recording is too short. Please hold the “aaah” for at least 3 seconds.", warnings, {}
    if peak < 0.01 or loud_db < -60:
        return "We could barely hear anything. Move closer to the microphone and try again.", warnings, {}
    if dur < 3.0:
        warnings.append("The recording is short. 4–6 seconds of steady sound gives a more reliable result.")
    if clip > 0.005:
        warnings.append("The sound was too loud and got distorted. Hold the phone a little further away.")
    if peak < 0.05:
        warnings.append("The recording is quiet. Moving a bit closer to the microphone may help.")
    snr = loud_db - floor_db
    # Only judge noise when the clip contains a quiet stretch (the page records ~1 s of room tone before the vowel).
    # A continuous vowel with no pause gives no noise reference, so we stay silent rather than guess.
    if 8 <= snr < 20:
        warnings.append("There seems to be background noise. A quieter room will give a more reliable result.")
    return None, warnings, dict(duration=dur, peak=peak, clip_fraction=clip, snr_db=loud_db - floor_db)


def analyze(path, sex):
    art = artifact()
    x, sr = read_audio(path)
    err, warnings, stats = quality_report(x, sr)
    if err:
        return dict(ok=False, error=err)

    # Normalised 16-bit mono copy so Praat reads every input the same way.
    tmp_wav = path + ".norm.wav"
    try:
        sf.write(tmp_wav, x, sr, subtype="PCM_16")
        feats = extract_features(tmp_wav, sex)
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
    if feats is None:
        return dict(ok=False, error="We couldn't find a steady “aaah” in this recording. Hold one smooth, continuous sound for about 5 seconds and try again.")

    if feats["dur_analysed"] < 2.0:
        warnings.append(f"Only {feats['dur_analysed']:.1f} seconds of steady voice were found. A longer, smoother “aaah” gives a more reliable result.")

    row = np.array([[feats[c] for c in art["features"]]], float)
    if not np.isfinite(row).all():
        return dict(ok=False, error="We couldn't measure this recording reliably. Please try again in a quieter spot.")
    raw = float(art["model"].predict_proba(row)[0, 1])
    p = float(art["platt"].predict_proba(logit(np.array([raw])).reshape(-1, 1))[0, 1])
    t = art["thresholds"]
    code = "LOW" if p < t["low"] else "MODERATE" if p < t["high"] else "ELEVATED"
    tier = TIERS[code]
    return dict(
        ok=True,
        tier=code,
        tier_label=tier["label"],
        headline=tier["headline"],
        summary=tier["summary"],
        next_steps=tier["steps"],
        score=p,
        thresholds=t,
        warnings=warnings,
        analysed_seconds=feats["dur_analysed"],
        measures=dict(
            pitch_hz=feats["f0_mean"],
            pitch_variation_hz=feats["f0_std"],
            jitter_pct=feats["jitter_local"] * 100,
            shimmer_pct=feats["shimmer_local"] * 100,
            hnr_db=feats["hnr"],
        ),
    )


@app.post("/api/analyze")
def api_analyze():
    f = request.files.get("audio")
    sex = request.form.get("sex", "M").upper()
    if f is None:
        return jsonify(ok=False, error="No recording received."), 400
    if sex not in ("M", "F"):
        sex = "M"
    fd, path = tempfile.mkstemp(suffix=".audio")
    os.close(fd)
    try:
        f.save(path)
        try:
            result = analyze(path, sex)
        except (RuntimeError, sf.LibsndfileError):
            return jsonify(ok=False, error="We couldn't read that file. Please record in the browser, or upload a WAV file."), 400
        return jsonify(result), (200 if result["ok"] else 422)
    except Exception:  # noqa: BLE001 - never leak internals to the page
        app.logger.exception("analysis failed")
        return jsonify(ok=False, error="Something went wrong while analysing. Please try again."), 500
    finally:
        if os.path.exists(path):
            os.remove(path)


@app.get("/api/health")
def health():
    return jsonify(ok=True, model_loaded=MODEL_PATH.exists())


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(STATIC, name)


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(STATIC, "favicon.ico")


if __name__ == "__main__":
    artifact()  # fail fast if the model is missing
    app.run(host="127.0.0.1", port=5000, debug=False)
