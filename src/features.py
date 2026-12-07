"""Acoustic feature extraction for sustained vowels (parselmouth/Praat).

Pipeline: load -> mono -> resample to 8 kHz (harmonises all corpora; matches telephone/phone bandwidth)
-> locate voiced region -> keep stable middle (drop onset/offset) -> Praat measures.

Feature groups
  praat core : f0 mean/std/min/max, jitter x5, shimmer x6, HNR, NHR          (standard Praat definitions)
  nonlinear  : PPE (approx. of Little 2009), DFA alpha                        (approximations; NOT bit-identical to UCI)
  mfcc       : mean/std of MFCC 1-12                                           (Praat MFCC)
Not implemented: RPDE, D2, spread1/2 (UCI-specific), so UCI-style 22-feature vectors cannot be reproduced exactly.
"""
import pathlib
import warnings

import numpy as np
import pandas as pd
import parselmouth
from concurrent.futures import ProcessPoolExecutor
from parselmouth.praat import call

BASE = pathlib.Path(__file__).parent.parent
TARGET_SR = 8000
MAX_SEG = 3.0          # seconds of stable voicing analysed (phone clips are ~3 s)
TRIM_FRAC = 0.15       # dropped from each end of the voiced region
F0_RANGE = {"M": (75, 300), "F": (100, 500)}
PERIOD = (0.0001, 0.02, 1.3)
SHIM = (0.0001, 0.02, 1.3, 1.6)

CORE = ["f0_mean", "f0_std", "f0_min", "f0_max",
        "jitter_local", "jitter_abs", "jitter_rap", "jitter_ppq5", "jitter_ddp",
        "shimmer_local", "shimmer_db", "shimmer_apq3", "shimmer_apq5", "shimmer_apq11", "shimmer_dda",
        "hnr", "nhr"]
NONLIN = ["ppe", "dfa"]
MFCC = [f"mfcc{i}_{s}" for i in range(1, 13) for s in ("mean", "std")]


def _load(path):
    snd = parselmouth.Sound(str(path))
    if snd.n_channels > 1:
        snd = snd.convert_to_mono()
    if int(snd.sampling_frequency) != TARGET_SR:
        snd = snd.resample(TARGET_SR)  # Praat's resample low-passes first
    return snd


def _stable_segment(snd, fmin, fmax):
    pitch = snd.to_pitch_cc(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    t = pitch.xs()
    voiced = np.where(f0 > 0)[0]
    if len(voiced) < 20:
        return None
    # longest run of voiced frames (allow 2-frame gaps)
    runs, start, prev = [], voiced[0], voiced[0]
    for i in voiced[1:]:
        if i - prev > 3:
            runs.append((start, prev)); start = i
        prev = i
    runs.append((start, prev))
    s, e = max(runs, key=lambda r: r[1] - r[0])
    t0, t1 = t[s], t[e]
    d = t1 - t0
    t0, t1 = t0 + TRIM_FRAC * d, t1 - TRIM_FRAC * d
    if t1 - t0 > MAX_SEG:
        mid = (t0 + t1) / 2
        t0, t1 = mid - MAX_SEG / 2, mid + MAX_SEG / 2
    if t1 - t0 < 0.4:
        return None
    return snd.extract_part(t0, t1, preserve_times=False)


def _ppe(f0):
    """Pitch period entropy (approx.): semitone deviation from the speaker's median f0, whitened with an AR(2) fit."""
    f0 = f0[f0 > 0]
    if len(f0) < 20:
        return np.nan
    st = 12 * np.log2(f0 / np.median(f0))
    st = st - st.mean()
    X = np.column_stack([st[1:-1], st[:-2]])
    coef, *_ = np.linalg.lstsq(X, st[2:], rcond=None)
    res = st[2:] - X @ coef
    hist, _ = np.histogram(res, bins=30)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log(p)).sum() / np.log(30))


def _dfa(x, scales=(16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)):
    x = np.asarray(x, float)
    y = np.cumsum(x - x.mean())
    F = []
    for s in scales:
        n = len(y) // s
        if n < 2:
            continue
        seg = y[: n * s].reshape(n, s)
        tt = np.arange(s)
        A = np.vstack([tt, np.ones(s)]).T
        coef, *_ = np.linalg.lstsq(A, seg.T, rcond=None)
        resid = seg.T - A @ coef
        F.append((s, np.sqrt((resid ** 2).mean())))
    if len(F) < 4:
        return np.nan
    s, f = np.array(F).T
    return float(np.polyfit(np.log(s), np.log(f), 1)[0])


def extract_features(path, sex="M"):
    """Return dict of features for one recording, or None if no usable voiced segment."""
    fmin, fmax = F0_RANGE.get(str(sex).upper(), (75, 500))
    snd = _load(path)
    seg = _stable_segment(snd, fmin, fmax)
    if seg is None:
        return None
    pitch = seg.to_pitch_cc(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    f0v = f0[f0 > 0]
    med = np.median(f0v)
    f0v = f0v[(f0v > 0.75 * med) & (f0v < 1.33 * med)]  # drop octave-error frames from f0 statistics
    f0 = np.where((f0 > 0.75 * med) & (f0 < 1.33 * med), f0, 0.0)
    pp = call(seg, "To PointProcess (periodic, cc)", fmin, fmax)
    out = dict(
        dur_analysed=seg.duration, voiced_frac=float((f0 > 0).mean()),
        f0_mean=float(f0v.mean()), f0_std=float(f0v.std()), f0_min=float(f0v.min()), f0_max=float(f0v.max()),
        jitter_local=call(pp, "Get jitter (local)", 0, 0, *PERIOD),
        jitter_abs=call(pp, "Get jitter (local, absolute)", 0, 0, *PERIOD),
        jitter_rap=call(pp, "Get jitter (rap)", 0, 0, *PERIOD),
        jitter_ppq5=call(pp, "Get jitter (ppq5)", 0, 0, *PERIOD),
        jitter_ddp=call(pp, "Get jitter (ddp)", 0, 0, *PERIOD),
        shimmer_local=call([seg, pp], "Get shimmer (local)", 0, 0, *SHIM),
        shimmer_db=call([seg, pp], "Get shimmer (local_dB)", 0, 0, *SHIM),
        shimmer_apq3=call([seg, pp], "Get shimmer (apq3)", 0, 0, *SHIM),
        shimmer_apq5=call([seg, pp], "Get shimmer (apq5)", 0, 0, *SHIM),
        shimmer_apq11=call([seg, pp], "Get shimmer (apq11)", 0, 0, *SHIM),
        shimmer_dda=call([seg, pp], "Get shimmer (dda)", 0, 0, *SHIM),
    )
    hnr = call(call(seg, "To Harmonicity (cc)", 0.01, fmin, 0.1, 1.0), "Get mean", 0, 0)
    out["hnr"] = hnr
    out["nhr"] = float(10 ** (-hnr / 10)) if np.isfinite(hnr) else np.nan
    out["ppe"] = _ppe(f0)
    out["dfa"] = _dfa(seg.values[0])
    mf = seg.to_mfcc(number_of_coefficients=12, window_length=0.025, time_step=0.01).to_array()  # (12, frames)
    for i in range(12):
        out[f"mfcc{i + 1}_mean"] = float(mf[i].mean())
        out[f"mfcc{i + 1}_std"] = float(mf[i].std())
    return out


def _safe(row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            feats = extract_features(BASE / row["path"], row["sex"])
        except Exception as e:  # keep batch alive; failures are reported
            return dict(path=row["path"], error=str(e))
    if feats is None:
        return dict(path=row["path"], error="no stable voiced segment")
    return dict(path=row["path"], **feats)


def main():
    man = pd.read_csv(BASE / "data" / "processed" / "manifest.csv")
    man = man[man.vowel.notna() & (man.group != "YHC")].reset_index(drop=True)
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(_safe, man.to_dict("records"), chunksize=8))
    feats = pd.DataFrame(rows)
    bad = feats[feats.get("error").notna()] if "error" in feats else feats.iloc[0:0]
    if len(bad):
        print(f"{len(bad)} files failed:\n", bad[["path", "error"]].to_string())
    out = man.merge(feats.drop(columns=["error"], errors="ignore"), on="path", how="inner").dropna(subset=["f0_mean"])
    dest = BASE / "data" / "processed" / "features.csv"
    out.to_csv(dest, index=False)
    print(f"{len(out)} recordings with features -> {dest}")


if __name__ == "__main__":
    main()
