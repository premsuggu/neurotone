"""Leak-free evaluation on extracted features.

1. Within-IPVS /a/: StratifiedGroupKFold by subject, repeated over seeds; recording- and subject-level AUC + bootstrap CI.
2. Cross-dataset: IPVS -> phone and phone -> IPVS.
3. Confound controls: age/sex only, recording-channel only (sr, level, noise floor), age only on phone set.
Outputs reports/eval_results.csv and reports/oof_predictions.csv.
"""
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import CORE, MFCC, NONLIN

warnings.filterwarnings("ignore")
BASE = pathlib.Path(__file__).parent.parent
REPORTS = BASE / "reports"
SEEDS = list(range(10))

FEATURE_SETS = {
    "core": CORE,
    "core+nonlin": CORE + NONLIN,
    "core+nonlin+mfcc": CORE + NONLIN + MFCC,
}


def make_models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
        "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=-1),
        "xgb": XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7,
                             eval_metric="logloss", random_state=0, n_jobs=4),
    }


def load():
    df = pd.read_csv(BASE / "data" / "processed" / "features.csv")
    df = df[df.task.isin(["VA1", "VA2"])].copy()
    audit = pd.read_csv(BASE / "data" / "processed" / "audio_audit.csv")[["path", "sr", "rms", "peak", "noise_floor_db", "snr_db"]]
    df = df.merge(audit, on="path", how="left")
    df["sex_f"] = (df.sex == "F").astype(int)
    return df


def fit_predict(model, Xtr, ytr, Xte):
    m = clone(model)
    if isinstance(m, XGBClassifier):
        m.set_params(scale_pos_weight=(ytr == 0).sum() / max((ytr == 1).sum(), 1))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def grouped_oof(df, cols, model, seeds=SEEDS):
    """Returns OOF probabilities, shape (n_seeds, n)."""
    X, y, g = df[cols].to_numpy(float), df.label.to_numpy(), df.subject_id.to_numpy()
    oof = np.full((len(seeds), len(df)), np.nan)
    for si, seed in enumerate(seeds):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            oof[si, te] = fit_predict(model, X[tr], y[tr], X[te])
    return oof


def subject_level(df, p):
    t = df[["subject_id", "label"]].assign(p=p).groupby("subject_id").agg(label=("label", "first"), p=("p", "mean"))
    return t.label.to_numpy(), t.p.to_numpy()


def summarize_oof(df, oof, n_boot=2000, seed=0):
    rec = [roc_auc_score(df.label, p) for p in oof]
    sub = []
    for p in oof:
        y, s = subject_level(df, p)
        sub.append(roc_auc_score(y, s))
    # bootstrap over subjects using seed-averaged OOF probabilities
    y, s = subject_level(df, oof.mean(0))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(rec_auc=np.mean(rec), rec_auc_sd=np.std(rec), subj_auc=np.mean(sub), subj_auc_sd=np.std(sub),
                subj_auc_ci_lo=lo, subj_auc_ci_hi=hi, n_rec=len(df), n_subj=len(y))


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load()
    ip, ph = df[df.dataset == "ipvs"].reset_index(drop=True), df[df.dataset == "phone"].reset_index(drop=True)
    print(f"IPVS /a/: {len(ip)} rec, {ip.subject_id.nunique()} subj | phone: {len(ph)} rec")
    print("IPVS age (PD vs EHC):", ip.groupby("group").age.mean().round(1).to_dict(), "| female frac:", ip.groupby("group").sex_f.mean().round(2).to_dict())
    print("phone age (PD vs HC):", ph.groupby("group").age.mean().round(1).to_dict(), "| female frac:", ph.groupby("group").sex_f.mean().round(2).to_dict())
    rows, oofs = [], {}

    # 1. within-IPVS grouped CV
    for fs, cols in FEATURE_SETS.items():
        for name, model in make_models().items():
            oof = grouped_oof(ip, cols, model)
            oofs[(fs, name)] = oof.mean(0)
            rows.append(dict(experiment="within_ipvs", features=fs, model=name, **summarize_oof(ip, oof)))
            r = rows[-1]
            print(f"within-IPVS {fs:18s} {name:7s} rec AUC {r['rec_auc']:.3f}  subj AUC {r['subj_auc']:.3f} [{r['subj_auc_ci_lo']:.2f},{r['subj_auc_ci_hi']:.2f}]")

    # 2. cross-dataset
    for fs, cols in FEATURE_SETS.items():
        for name, model in make_models().items():
            for src, tgt, tag in ((ip, ph, "ipvs->phone"), (ph, ip, "phone->ipvs")):
                p = fit_predict(model, src[cols].to_numpy(float), src.label.to_numpy(), tgt[cols].to_numpy(float))
                auc = roc_auc_score(tgt.label, p)
                rows.append(dict(experiment=tag, features=fs, model=name, rec_auc=auc, n_rec=len(tgt)))
                print(f"{tag:12s} {fs:18s} {name:7s} AUC {auc:.3f}")

    # 3. confound controls
    controls = {
        "age+sex": ["age", "sex_f"],
        "channel(sr,rms,noise_floor,snr)": ["sr", "rms", "noise_floor_db", "snr_db"],
        "noise_floor_only": ["noise_floor_db"],
    }
    for cname, cols in controls.items():
        for name in ("logreg", "rf"):
            oof = grouped_oof(ip, cols, make_models()[name])
            r = summarize_oof(ip, oof)
            rows.append(dict(experiment="control_within_ipvs", features=cname, model=name, **r))
            print(f"CONTROL {cname:32s} {name:7s} rec AUC {r['rec_auc']:.3f}  subj AUC {r['subj_auc']:.3f}")
    # 4. noise-floor-matched subset (partial deconfounding; inconclusive if channel-only AUC stays high)
    mt = ip[(ip.noise_floor_db > -70) & (ip.noise_floor_db < -30)].reset_index(drop=True)
    print(f"MATCHED subset (noise floor -70..-30 dB): {len(mt)} rec, {mt.groupby('group').subject_id.nunique().to_dict()} subjects")
    for cname, cols in (("channel(sr,rms,noise_floor,snr)", controls["channel(sr,rms,noise_floor,snr)"]), ("voice core+nonlin", CORE + NONLIN)):
        for name in ("logreg", "rf"):
            r = summarize_oof(mt, grouped_oof(mt, cols, make_models()[name], seeds=SEEDS[:5]), n_boot=500)
            rows.append(dict(experiment="matched_noise_floor", features=cname, model=name, **r))
            print(f"MATCHED {cname:32s} {name:7s} rec AUC {r['rec_auc']:.3f}  subj AUC {r['subj_auc']:.3f}")
    print("CONTROL phone: age-only AUC (higher age -> PD) =", round(roc_auc_score(ph.label, ph.age), 3))
    rows.append(dict(experiment="control_phone", features="age_raw", model="-", rec_auc=roc_auc_score(ph.label, ph.age), n_rec=len(ph)))

    pd.DataFrame(rows).to_csv(REPORTS / "eval_results.csv", index=False)
    oofdf = ip[["path", "subject_id", "label"]].copy()
    for (fs, name), p in oofs.items():
        oofdf[f"{fs}|{name}"] = p
    oofdf.to_csv(REPORTS / "oof_predictions.csv", index=False)


if __name__ == "__main__":
    main()
