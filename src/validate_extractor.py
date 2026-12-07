"""Validate our Praat feature extractor against the synthetic-vowel reference table (jitter %, shimmer %, HNR dB).
The base <record>.wav files are the reference signals that dataset.csv describes."""
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from src.features import extract_features

BASE = pathlib.Path(__file__).parent.parent
SYN = BASE / "data" / "raw" / "figshare_synthetic"


def main():
    ref = pd.read_csv(SYN / "dataset.csv")
    rows = []
    for r in ref.itertuples():
        f = extract_features(SYN / "records" / "records" / f"{r.record}.wav", sex="M")
        if f:
            rows.append(dict(record=r.record, ours_jitter=f["jitter_local"] * 100, ours_shimmer=f["shimmer_local"] * 100, ours_hnr=f["hnr"]))
    m = ref.merge(pd.DataFrame(rows), on="record").replace([np.inf, -np.inf], np.nan).dropna()
    res = []
    for name, a, b in (("jitter (%)", "jitter", "ours_jitter"), ("shimmer (%)", "shimmer", "ours_shimmer"), ("HNR (dB)", "HNR", "ours_hnr")):
        res.append(dict(feature=name, n=len(m), pearson_r=pearsonr(m[a], m[b])[0], spearman=spearmanr(m[a], m[b])[0],
                        MAE=float(np.abs(m[a] - m[b]).mean()), ref_mean=m[a].mean(), ours_mean=m[b].mean()))
    out = pd.DataFrame(res)
    print(out.round(3).to_string(index=False))
    out.to_csv(BASE / "reports" / "extractor_validation.csv", index=False)


if __name__ == "__main__":
    main()
