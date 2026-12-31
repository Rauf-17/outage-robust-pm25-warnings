"""Online outage-conditional intervals (adaptive conformal inference, Gibbs & Candes 2021).

Split conformal assumes calibration (2022) and test (2023-2024) errors are exchangeable.
They are not (the network drifts), so coverage falls below nominal. Here each
outage bin keeps its own miscoverage level alpha_b and score pool; after each
target day is observed, alpha_b <- alpha_b + gamma * (alpha - err) and that day's
scores join the pool. Only errors on days already observed are used, so the
procedure is causal. Run after 07_daily_outage.py.

Usage: python scripts/08_online_intervals.py --res results/daily
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aqibench.aqi import category_names, pm25_to_category  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=Path, required=True)
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--gamma", type=float, default=0.01)
ap.add_argument("--window", type=int, default=365, help="days of past scores kept per bin")
a = ap.parse_args()

cal = pd.read_parquet(a.res / "cal_scores.parquet")
tp = pd.read_parquet(a.res / "test_predictions.parquet")
names = category_names("legacy_1999")


def stale_bin(x):
    return np.select([x == 0, x <= 2, x <= 6], [0, 1, 2], 3)


rows = []
for scen, df in tp.groupby("scenario"):
    df = df.sort_values("target_day").reset_index(drop=True)
    df["bin"] = stale_bin(df["days_since_obs"].to_numpy())
    s_all = np.abs(np.log1p(df["y"]) - np.log1p(df["p"])).to_numpy()
    for method in ("static_bin", "aci_bin", "aci_pooled"):
        pools = {b: list(zip(cal.loc[cal.bin == b, "target_day"], cal.loc[cal.bin == b, "score"])) for b in range(4)}
        pools["all"] = list(zip(cal["target_day"], cal["score"]))
        alpha_t = {k: a.alpha for k in pools}
        lo = np.empty(len(df)); hi = np.empty(len(df))
        for day, g in df.groupby("target_day", sort=True):
            idx = g.index.to_numpy()
            for i in idx:
                key = "all" if method == "aci_pooled" else int(df.at[i, "bin"])
                if not pools[key]:
                    key = "all"
                sc = np.array([v for _, v in pools[key]])
                lev = 1 - alpha_t[key] if method != "static_bin" else 1 - a.alpha
                lev = min(max(lev, 0.0), 1.0)
                q = np.quantile(sc, lev, method="higher") if lev < 1 else np.inf
                lp = np.log1p(df.at[i, "p"])
                lo[i], hi[i] = np.expm1(lp - q), np.expm1(lp + q)
            if method == "static_bin":
                continue
            # day observed: update alphas and pools (causal)
            for i in idx:
                key = "all" if method == "aci_pooled" else int(df.at[i, "bin"])
                err = float(not (lo[i] <= df.at[i, "y"] <= hi[i]))
                alpha_t[key] += a.gamma * (a.alpha - err)
                pools[key].append((day, s_all[i]))
            cutoff = day - pd.Timedelta(days=a.window)
            for k in pools:
                if len(pools[k]) > 200:
                    pools[k] = [(d, v) for d, v in pools[k] if d >= cutoff] or pools[k][-200:]
        y = df["y"].to_numpy()
        cov = (y >= lo) & (y <= hi)
        cat = pm25_to_category(y, "legacy_1999")
        rows.append({"scenario": scen, "method": method, "category": "All", "coverage": cov.mean(),
                     "median_width": float(np.median(hi - lo)), "n": len(y)})
        for c in np.unique(cat[cat >= 0]):
            m = cat == c
            rows.append({"scenario": scen, "method": method, "category": names[c], "coverage": cov[m].mean(),
                         "median_width": float(np.median((hi - lo)[m])), "n": int(m.sum())})
out = pd.DataFrame(rows)
out.to_csv(a.res / "daily_online_intervals.csv", index=False)
print(out[out.category == "All"].pivot(index="method", columns="scenario", values="coverage").round(3).to_string())
print(out[out.category == "All"].pivot(index="method", columns="scenario", values="median_width").round(1).to_string())
