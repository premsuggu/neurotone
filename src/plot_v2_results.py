"""Figure for the corrected (leak-free) evaluation, drawn from reports/*.csv -> visualizations/06_v2_evaluation.png"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = pathlib.Path(__file__).parent.parent
ev = pd.read_csv(BASE / "reports" / "eval_results.csv")
leg = pd.read_csv(BASE / "reports" / "legacy_uci_grouped.csv")
BLUE, GREY, ORANGE, RED = "#0e7c86", "#9aa5b1", "#d9822b", "#c2410c"


def row(exp, feats, model):
    return ev[(ev.experiment == exp) & (ev.features == feats) & (ev.model == model)].iloc[0]


fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
plt.rcParams.update({"font.size": 10})

# A: within-IPVS, subject-level AUC, voice model vs controls
items = [
    ("Voice model\ncore+nonlinear\n(logreg)", row("within_ipvs", "core+nonlin", "logreg"), BLUE),
    ("Voice model\ncore only\n(logreg)", row("within_ipvs", "core", "logreg"), BLUE),
    ("CONTROL\nchannel stats\n(no voice)", row("control_within_ipvs", "channel(sr,rms,noise_floor,snr)", "rf"), RED),
    ("CONTROL\nnoise floor only", row("control_within_ipvs", "noise_floor_only", "rf"), RED),
    ("CONTROL\nage + sex", row("control_within_ipvs", "age+sex", "rf"), GREY),
]
x = range(len(items))
vals = [r.subj_auc for _, r, _ in items]
err = [[r.subj_auc - r.subj_auc_ci_lo for _, r, _ in items], [r.subj_auc_ci_hi - r.subj_auc for _, r, _ in items]]
ax[0].bar(x, vals, color=[c for *_, c in items], yerr=err, capsize=4)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels([n for n, *_ in items], fontsize=8)
for i, v in enumerate(vals): ax[0].text(i, 0.03, f"{v:.2f}", ha="center", color="white", fontweight="bold")
ax[0].set_title("A. Within Italian data (47 speakers)\nsubject-level AUC, grouped CV, 95% CI", fontsize=10)

# B: cross-dataset transfer
tr = [("Italian → phone", row("ipvs->phone", "core+nonlin", "logreg").rec_auc), ("phone → Italian", row("phone->ipvs", "core+nonlin", "logreg").rec_auc),
      ("Age alone\n(phone set)", row("control_phone", "age_raw", "-").rec_auc)]
ax[1].bar(range(3), [v for _, v in tr], color=[BLUE, BLUE, GREY])
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([n for n, _ in tr], fontsize=8)
for i, (_, v) in enumerate(tr): ax[1].text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
ax[1].set_title("B. Train on one dataset, test on the other\nrecording-level AUC (logreg, core+nonlinear)", fontsize=10)

# C: legacy UCI leakage
w = 0.38
models = ["logreg", "rf", "xgb"]
lk = [leg[(leg.model == m) & leg.scheme.str.contains("LEAKY")].auc.iloc[0] for m in models]
gr = [leg[(leg.model == m) & (leg.scheme == "grouped_by_subject")].auc.iloc[0] for m in models]
ax[2].bar([i - w / 2 for i in range(3)], lk, w, color=ORANGE, label="Recordings split at random (leaky)")
ax[2].bar([i + w / 2 for i in range(3)], gr, w, color=BLUE, label="Split by person")
for i in range(3):
    ax[2].text(i - w / 2, lk[i] + 0.015, f"{lk[i]:.2f}", ha="center", fontsize=9)
    ax[2].text(i + w / 2, gr[i] + 0.015, f"{gr[i]:.2f}", ha="center", fontsize=9)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["Logistic\nregression", "Random\nforest", "XGBoost"])
ax[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False); ax[2].set_title("C. Original UCI table (31 people)\nAUC with and without the leak", fontsize=10)

for a in ax:
    a.axhline(0.5, color="black", ls="--", lw=1); a.set_ylim(0, 1.08); a.set_ylabel("AUC"); a.spines[["top", "right"]].set_visible(False)
ax[0].text(-0.45, 0.515, "chance", ha="left", fontsize=8)
fig.suptitle("NeuroTone v2: leak-free evaluation. A model that never hears a voice scores as well as the voice model (A), and nothing transfers across datasets (B).", fontsize=11, y=1.02)
fig.tight_layout()
out = BASE / "visualizations" / "06_v2_evaluation.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
