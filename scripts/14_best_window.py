"""Go/no-go test: does a forecast-selected 'best 3 hours' beat a fixed daily time?

At the end of day D we pick, for day D+1, the contiguous 3-hour window between 06:00 and 21:00
local time with the lowest forecast PM2.5. Exposure = actual mean PM2.5 in the chosen window.
Strategies compared on test days 2023-2024 (one station):
  fixed_9am      : 09:00-12:00 every day (a typical errand / school-commute slot)
  fixed_best     : the window with the lowest training-period mean for that calendar month
  yesterday      : the best window of day D's observed profile
  forecast       : the best window of a LightGBM hourly forecast for D+1 (features known at end of D)
  oracle         : the actual best window of D+1 (upper bound)
Train 2013-2021, early stopping on 2022. Day-block bootstrap CIs for exposure differences.

Usage: python scripts/14_best_window.py --data data/camsbd_hourly.parquet --station darussalam_dhaka --out results/best_window
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--station", default="darussalam_dhaka")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--start-hour", type=int, default=6)
ap.add_argument("--end-hour", type=int, default=21, help="last window ends at this hour")
ap.add_argument("--width", type=int, default=3)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

h = pd.read_parquet(a.data, columns=["station", "time", "pm25", "temp", "rh", "ws"])
h = h[h["station"] == a.station].copy()
h["t"] = h["time"].dt.tz_convert("Asia/Dhaka").dt.tz_localize(None)
h = h.set_index("t").sort_index()[["pm25", "temp", "rh", "ws"]]
h = h[~h.index.duplicated()].asfreq("h")
h["day"], h["hour"] = h.index.floor("D"), h.index.hour
P = h.pivot_table(index="day", columns="hour", values="pm25", dropna=False).reindex(columns=range(24))
M = {v: h.pivot_table(index="day", columns="hour", values=v, dropna=False).reindex(columns=range(24)) for v in ("temp", "rh", "ws")}
days = P.index
HOURS = list(range(a.start_hour, a.end_hour - a.width + 1))  # window start hours
WIN = {s: list(range(s, s + a.width)) for s in HOURS}
active = list(range(a.start_hour, a.end_hour))

# ---- hourly forecast model: one global model over (day D+1, hour) rows, inputs from day D
rows = []
for i in range(1, len(days)):
    d0, d1 = days[i - 1], days[i]
    if (d1 - d0).days != 1:
        continue
    prev = P.loc[d0].to_numpy()
    feat_common = {f"pm_h{k}": prev[k] for k in range(24)}
    feat_common.update({"pm_mean": np.nanmean(prev) if np.isfinite(prev).sum() >= 18 else np.nan,
                        "pm_eve": np.nanmean(prev[18:24]) if np.isfinite(prev[18:24]).sum() >= 4 else np.nan,
                        "temp_mean": np.nanmean(M["temp"].loc[d0]), "rh_mean": np.nanmean(M["rh"].loc[d0]),
                        "ws_mean": np.nanmean(M["ws"].loc[d0]), "month": d1.month, "dow": d1.dayofweek})
    for hr in active:
        rows.append({**feat_common, "hour": hr, "day": d1, "y": P.at[d1, hr]})
R = pd.DataFrame(rows)
R = R[R["pm_mean"].notna()]  # require a mostly complete day D (data present); outages are covered elsewhere
FE = [c for c in R.columns if c not in ("day", "y")]
tr = R[(R["day"] < "2022-01-01") & R["y"].notna()]
va = R[(R["day"] >= "2022-01-01") & (R["day"] < "2023-01-01") & R["y"].notna()]
te = R[(R["day"] >= "2023-01-01") & (R["day"] < "2025-01-01")]
params = {"objective": "regression_l1", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 100,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": 42,
          "num_threads": 4}
mdl = lgb.train(params, lgb.Dataset(tr[FE], np.log1p(tr["y"].clip(lower=0))), 5000,
                valid_sets=[lgb.Dataset(va[FE], np.log1p(va["y"].clip(lower=0)))],
                callbacks=[lgb.early_stopping(200, verbose=False)])
te = te.assign(p=np.expm1(mdl.predict(te[FE], num_iteration=mdl.best_iteration)))

# ---- strategies, evaluated on test days whose active hours are all observed
train_prof = P[(P.index < "2022-01-01")]
month_best = {}
for m in range(1, 13):
    prof = train_prof[train_prof.index.month == m].mean()
    month_best[m] = min(HOURS, key=lambda s: prof[WIN[s]].mean())
recs = []
for d1, g in te.groupby("day"):
    act = P.loc[d1, active]
    if act.isna().any():
        continue
    prev = P.loc[d1 - pd.Timedelta(days=1)]
    fc = g.set_index("hour")["p"]
    win_val = {s: P.loc[d1, WIN[s]].mean() for s in HOURS}
    pick = {
        "fixed_9am": 9,
        "fixed_best": month_best[d1.month],
        "yesterday": min(HOURS, key=lambda s: prev[WIN[s]].mean() if prev[WIN[s]].notna().all() else np.inf),
        "forecast": min(HOURS, key=lambda s: fc[WIN[s]].mean()),
        "oracle": min(HOURS, key=lambda s: win_val[s]),
    }
    r = {"day": d1, "daily_active_mean": act.mean(), "range_active": win_val[max(HOURS, key=win_val.get)] - win_val[pick["oracle"]]}
    for k, s in pick.items():
        r[f"{k}_start"], r[k] = s, win_val[s]
    recs.append(r)
D = pd.DataFrame(recs)
D["winter"] = D["day"].dt.month.isin([11, 12, 1, 2])
D.to_csv(a.out / "best_window_days.csv", index=False)


def boot(x, n=2000):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), (n, len(x)))
    return np.quantile(x[idx].mean(1), [0.025, 0.975])


summ = {"station": a.station, "n_test_days": int(len(D)), "window": f"{a.width} h between {a.start_hour}:00 and {a.end_hour}:00"}
out = []
for subset, q in (("all", D), ("Nov-Feb", D[D["winter"]]), ("Mar-Oct", D[~D["winter"]])):
    row = {"subset": subset, "n_days": len(q)}
    for k in ("fixed_9am", "fixed_best", "yesterday", "forecast", "oracle"):
        row[f"{k}_mean"] = q[k].mean()
    for k in ("yesterday", "forecast", "oracle"):
        diff = q[k] - q["fixed_best"]
        lo, hi = boot(diff)
        row[f"{k}_minus_fixed_best"] = diff.mean()
        row[f"{k}_ci"] = f"{lo:.1f} to {hi:.1f}"
        row[f"{k}_pct_vs_fixed_best"] = 100 * diff.mean() / q["fixed_best"].mean()
        row[f"{k}_share_days_better"] = float((diff < 0).mean())
    d9 = q["forecast"] - q["fixed_9am"]
    lo, hi = boot(d9)
    row["forecast_minus_9am"], row["forecast_minus_9am_ci"] = d9.mean(), f"{lo:.1f} to {hi:.1f}"
    row["forecast_pct_vs_9am"] = 100 * d9.mean() / q["fixed_9am"].mean()
    row["fixed_best_pct_vs_9am"] = 100 * (q["fixed_best"] - q["fixed_9am"]).mean() / q["fixed_9am"].mean()
    row["share_days_forecast_window_below_65.5"] = float((q["forecast"] < 65.5).mean())
    row["share_days_fixed_best_window_below_65.5"] = float((q["fixed_best"] < 65.5).mean())
    row["share_days_daily_mean_below_65.5"] = float((q["daily_active_mean"] < 65.5).mean())
    out.append(row)
S = pd.DataFrame(out)
S.to_csv(a.out / "best_window_summary.csv", index=False)
summ["fixed_best_start_by_month"] = month_best
json.dump(summ, open(a.out / "best_window_info.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250)
print(json.dumps(summ, default=str))
print(S.T.to_string())
