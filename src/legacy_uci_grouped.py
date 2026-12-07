"""Re-evaluate the original 195-row UCI data with subject-grouped CV (leak-free). Subject = S## token in `name`."""
import pathlib, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
BASE = pathlib.Path(__file__).parent.parent

def main():
    df = pd.read_csv(BASE / "data" / "raw" / "uci_parkinsons" / "parkinsons.csv")
    g = df["name"].str.extract(r"(S\d+)")[0]
    X, y = df.drop(columns=["name", "status"]).to_numpy(float), df["status"].to_numpy()
    print(f"{len(df)} rows, {g.nunique()} subjects, PD subjects {g[y==1].nunique()}, HC subjects {g[y==0].nunique()}")
    models = {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
        "rf": lambda: RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=-1),
        "xgb": lambda: XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, eval_metric="logloss", random_state=0, n_jobs=4),
    }
    rows = []
    for name, mk in models.items():
        for scheme in ("naive_recording_split(LEAKY)", "grouped_by_subject"):
            aucs, sens, spec = [], [], []
            for seed in range(10):
                cv = StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y) if scheme.startswith("naive") else \
                     StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g)
                oof = np.zeros(len(y))
                for tr, te in cv:
                    m = mk()
                    if name == "xgb": m.set_params(scale_pos_weight=(y[tr] == 0).sum() / (y[tr] == 1).sum())
                    m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y, oof)); pred = (oof >= .5).astype(int)
                sens.append(recall_score(y, pred)); spec.append(recall_score(y, pred, pos_label=0))
            rows.append(dict(model=name, scheme=scheme, auc=np.mean(aucs), auc_sd=np.std(aucs), sens=np.mean(sens), spec=np.mean(spec)))
            print(rows[-1])
    pd.DataFrame(rows).to_csv(BASE / "reports" / "legacy_uci_grouped.csv", index=False)

if __name__ == "__main__":
    main()
