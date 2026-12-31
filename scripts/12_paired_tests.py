"""Paired day-block bootstrap of MAE differences between models, per outage scenario.

Uses the per-row predictions saved by 07 (pred_* columns) and, if present, 10 (neural).
Difference = MAE(model A) - MAE(model B); negative means A is better. Resampling whole
target days keeps the cross-station correlation of errors on the same day.

Usage: python scripts/12_paired_tests.py --daily results/daily_v2 --neural results/neural_v2 --out results/daily_v2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--daily", type=Path, required=True)
ap.add_argument("--neural", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n-boot", type=int, default=2000)
a = ap.parse_args()
rng = np.random.default_rng(42)

tp = pd.read_parquet(a.daily / "test_predictions.parquet")
nn = None
if a.neural and a.neural.exists():
    parts = [pd.read_parquet(f) for f in sorted(a.neural.glob("*/neural_test_predictions.parquet"))]
    if parts:
        nn = parts[0][["station", "target_day"]].copy()
        for p in parts:
            assert (p["station"].to_numpy() == nn["station"].to_numpy()).all()
            for c in p.columns:
                if c not in ("station", "target_day", "y"):
                    nn[c] = p[c].to_numpy()
L_OF = {"observed": 0, "outage_1d": 1, "outage_3d": 3, "outage_7d": 7}
PAIRS = [("gbm_net_aug", "persistence"), ("gbm_net_aug", "scaled_neighbour"), ("gbm_net_aug", "gbm_net_aug_nostation"),
         ("gbm_net", "persistence"), ("gru_aug", "gbm_net_aug"), ("gru_aug", "gru_aug_noid"),
         ("ggru_aug", "ggru_aug_noid"), ("gru_aug", "scaled_neighbour"), ("gru_aug_noid", "persistence"),
         ("gbm_net_aug_nostation", "persistence"), ("gbm_net_aug", "impute_locf_gbm_net"),
         ("gbm_net_aug", "impute_reg_gbm_net"), ("impute_reg_gbm_net", "persistence"), ("gru_aug", "impute_reg_gbm_net")]
rows = []
for scen, L in L_OF.items():
    df = tp[tp["scenario"] == scen].reset_index(drop=True)
    cols = {c[5:]: df[c].to_numpy() for c in df.columns if c.startswith("pred_")}
    if nn is not None:
        assert (nn["station"].to_numpy() == df["station"].to_numpy()).all()
        for c in nn.columns:
            if c.endswith(f"_L{L}"):
                cols[c[: -len(f"_L{L}")]] = nn[c].to_numpy()
    y = df["y"].to_numpy()
    d = pd.to_datetime(df["target_day"]).to_numpy()
    ud = np.unique(d)
    pos = [np.where(d == k)[0] for k in ud]
    for A, B in PAIRS:
        if A not in cols or B not in cols:
            continue
        ea, eb = np.abs(y - cols[A]), np.abs(y - cols[B])
        diff = ea.mean() - eb.mean()
        # per-day sums allow fast resampling
        sa = np.array([ea[i].sum() for i in pos]); sb = np.array([eb[i].sum() for i in pos])
        n = np.array([len(i) for i in pos])
        idx = rng.integers(0, len(ud), (a.n_boot, len(ud)))
        bd = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
        lo, hi = np.quantile(bd, [0.025, 0.975])
        p_two = min(1.0, 2 * min((bd >= 0).mean(), (bd <= 0).mean()))
        rows.append({"scenario": scen, "A": A, "B": B, "MAE_A": ea.mean(), "MAE_B": eb.mean(), "diff": diff,
                     "ci_lo": lo, "ci_hi": hi, "p_boot": p_two})
out = pd.DataFrame(rows)
out.to_csv(a.out / "paired_tests.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string())
