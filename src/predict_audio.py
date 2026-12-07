"""Score a sustained-vowel recording (/a/): python -m src.predict_audio recording.wav [--sex M|F]"""
import argparse, pathlib
import joblib, numpy as np
from src.features import extract_features
from src.calibrate_and_train import logit

BASE = pathlib.Path(__file__).parent.parent
REC = {"LOW": "Voice measures within the range of the healthy reference group. Routine screening.",
       "MODERATE": "Inconclusive. Re-record in 3-5 days in a quiet room; consider clinical advice if it persists.",
       "ELEVATED": "Voice measures resemble the Parkinson's reference group. Clinical neurological evaluation advised."}


def score(path, sex="M"):
    art = joblib.load(BASE / "models" / "neurotone_v2.joblib")
    f = extract_features(path, sex)
    if f is None:
        return dict(error="No stable sustained voicing found. Re-record a steady /a/ for 3+ seconds.")
    x = np.array([[f[c] for c in art["features"]]], float)
    raw = art["model"].predict_proba(x)[0, 1]
    p = float(art["platt"].predict_proba(logit(np.array([raw])).reshape(-1, 1))[0, 1])
    t = art["thresholds"]
    code = "LOW" if p < t["low"] else "MODERATE" if p < t["high"] else "ELEVATED"
    return dict(risk_probability=p, tier=code, recommendation=REC[code], analysed_seconds=f["dur_analysed"],
                caveat="Research prototype trained on a small Italian cohort; not a diagnostic device.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("--sex", default="M")
    a = ap.parse_args()
    for k, v in score(a.wav, a.sex).items(): print(f"{k}: {v}")
