"""Calibrate (Platt, cross-fitted) and choose triage cut-points from OUT-OF-FOLD predictions only, then fit the final model.

Final model: standardized logistic regression on core+nonlin features (IPVS /a/), best subject-level CV in evaluate.py.
Triage cut-points: Low/Moderate boundary = highest cut with OOF sensitivity >= 0.90; Moderate/Elevated = lowest cut with specificity >= 0.90.
"""
import json, pathlib, warnings
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from src.evaluate import load, make_models, grouped_oof, subject_level
from src.features import CORE, NONLIN
warnings.filterwarnings("ignore")
BASE = pathlib.Path(__file__).parent.parent
COLS = CORE + NONLIN


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def main():
    ip = load(); ip = ip[ip.dataset == "ipvs"].reset_index(drop=True)
    oof = grouped_oof(ip, COLS, make_models()["logreg"], seeds=list(range(10)))      # (seeds, n) raw out-of-fold probs
    # Platt scaling cross-fitted by subject so calibration is itself evaluated out-of-sample
    y, g = ip.label.to_numpy(), ip.subject_id.to_numpy()
    raw, cal = oof.mean(0), np.zeros(len(ip))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=123).split(raw, y, g):
        pl = LogisticRegression(C=1e6).fit(logit(raw[tr]).reshape(-1, 1), y[tr])
        cal[te] = pl.predict_proba(logit(raw[te]).reshape(-1, 1))[:, 1]
    print(f"Brier raw {brier_score_loss(y, raw):.3f} -> Platt (cross-fitted) {brier_score_loss(y, cal):.3f};  AUC {roc_auc_score(y, raw):.3f}")

    # Cut-points from subject-level OOF calibrated probabilities
    ys, ps = subject_level(ip, cal)
    grid = np.linspace(0.05, 0.95, 91)
    sens = np.array([(ps[ys == 1] >= t).mean() for t in grid]); spec = np.array([(ps[ys == 0] < t).mean() for t in grid])
    low = float(grid[np.where(sens >= 0.90)[0].max()]) if (sens >= 0.90).any() else 0.30
    high = float(grid[np.where(spec >= 0.90)[0].min()]) if (spec >= 0.90).any() else 0.65
    high = max(high, low + 0.05)
    tier = np.where(ps < low, "LOW", np.where(ps < high, "MODERATE", "ELEVATED"))
    comp = pd.crosstab(pd.Series(tier, name="tier"), pd.Series(ys, name="true").map({0: "healthy", 1: "PD"}))
    print(f"cut-points: low<{low:.2f} <= moderate < {high:.2f} <= elevated  (subject level, n={len(ys)})\n{comp}")

    # Final fit on all data
    model = make_models()["logreg"].fit(ip[COLS].to_numpy(float), y)
    platt = LogisticRegression(C=1e6).fit(logit(raw).reshape(-1, 1), y)
    joblib.dump(dict(model=model, platt=platt, features=COLS, thresholds=dict(low=low, high=high),
                     trained_on="IPVS /a/ (elderly HC vs PD), 8 kHz harmonised", n_subjects=int(len(ys))), BASE / "models" / "neurotone_v2.joblib")
    json.dump(dict(low=low, high=high, brier_raw=brier_score_loss(y, raw), brier_platt=brier_score_loss(y, cal),
                   tier_vs_truth=comp.to_dict()), open(BASE / "reports" / "calibration.json", "w"), indent=2, default=float)
    print("saved models/neurotone_v2.joblib")


if __name__ == "__main__":
    main()
