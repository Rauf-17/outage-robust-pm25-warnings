"""Replication of the outage protocol on AQI-36 (Beijing, 36 stations, hourly PM2.5, May 2014 - Apr 2015).

AQI-36 is the standard imputation benchmark (ST-MVL; used by GRIN, CSDI, PriSTI). We use the
'ground' file (observed values, with their natural gaps), not the file with extra artificial masks.
It has PM2.5 only: no other pollutants and no weather, so the own-station inputs are PM2.5 lags.

Same design as 07_daily_outage.py: next-day 24-h mean, chronological split fixed before training
(train 2014-05-01..2014-12-31, val 2015-01, test 2015-02-01..2015-04-30), persistence and
climatology baselines, LightGBM own / net / net+aug, simulated outages of 1, 3, 7 days,
natural outages, pooled vs outage-bin x category conformal. Writes cal_scores.parquet and
test_predictions.parquet so 08_online_intervals.py can be run on the output.

Usage: python scripts/11_aqi36_replication.py --ground /path/pm25_ground.txt --out results/aqi36
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aqibench import metrics  # noqa: E402
from aqibench.aqi import pm25_to_category  # noqa: E402
from aqibench.conformal import _q  # noqa: E402
from aqibench.config import CFG  # noqa: E402
from aqibench.models import GBM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ground", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n-boot", type=int, default=500)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(CFG.seed)
TRAIN_END, VAL_END, TEST_END = pd.Timestamp("2015-01-01"), pd.Timestamp("2015-02-01"), pd.Timestamp("2015-05-01")
OUTAGE_L = (1, 3, 7)
SCHEMES = ("legacy_1999", "us_epa_2024")

h = pd.read_csv(a.ground, parse_dates=["datetime"])
h = h.set_index("datetime")
# hour-ending timestamps: 00:00 belongs to the previous day (as in 07)
day = h.index.floor("D")
day = day.where(h.index.hour != 0, day - pd.Timedelta(days=1))
cnt = h.groupby(day).count()
wide = h.groupby(day).mean()
wide = wide.where(cnt >= 18)
wide.index.name = None
wide = wide.asfreq("D")
stations = list(wide.columns)
days = wide.index

corr = wide[wide.index < TRAIN_END].corr(min_periods=100)
neigh = {s: list(corr[s].drop(s).dropna().sort_values(ascending=False).index[:3]) for s in stations}


def station_frame(s):
    d = wide[s]
    f = pd.DataFrame(index=days)
    for L in range(7):
        f[f"pm25_lag{L}"] = d.shift(L)
    f["pm25_mean7"] = d.rolling(7, min_periods=4).mean()
    nb = wide[neigh[s]]
    f["nb_mean_lag0"] = nb.mean(axis=1)
    f["nb_mean_lag1"] = nb.shift(1).mean(axis=1)
    f["nb_max_lag0"] = nb.max(axis=1)
    f["net_median_lag0"] = wide.drop(columns=s).median(axis=1)
    f["net_median_lag1"] = wide.drop(columns=s).shift(1).median(axis=1)
    f["nb_mean_change"] = f["nb_mean_lag0"] - f["nb_mean_lag1"]
    tgt = days + pd.Timedelta(days=1)
    f["tgt_doy_sin"] = np.sin(2 * np.pi * tgt.dayofyear / 365.25)
    f["tgt_doy_cos"] = np.cos(2 * np.pi * tgt.dayofyear / 365.25)
    f["tgt_dow"] = tgt.dayofweek
    f["y"] = d.shift(-1)
    f["station"] = s
    f["issue_day"] = days
    f["target_day"] = tgt
    return f


S = pd.concat([station_frame(s) for s in stations], ignore_index=True)
S["station"] = pd.Categorical(S["station"], categories=stations)
S["split"] = np.select([S["issue_day"] < TRAIN_END, S["issue_day"] < VAL_END, S["issue_day"] < TEST_END],
                       ["train", "val", "test"], "none")
S.loc[(S["split"] == "train") & (S["target_day"] >= TRAIN_END), "split"] = "none"
S.loc[(S["split"] == "val") & (S["target_day"] >= VAL_END), "split"] = "none"
S = S[S["y"].notna() & (S["split"] != "none")].reset_index(drop=True)
OWN_COLS = [f"pm25_lag{L}" for L in range(7)] + ["pm25_mean7"]
NET_COLS = [c for c in S.columns if c.startswith(("nb_", "net_"))]
BASE_COLS = ["tgt_doy_sin", "tgt_doy_cos", "tgt_dow", "station"]
STALE = ["days_since_obs", "last_valid_pm25"]


def add_staleness(df):
    lags = df[[f"pm25_lag{L}" for L in range(7)]].to_numpy()
    valid = ~np.isnan(lags)
    first = np.where(valid.any(axis=1), valid.argmax(axis=1), 7)
    df = df.copy()
    df["days_since_obs"] = first
    df["last_valid_pm25"] = np.where(first < 7, lags[np.arange(len(df)), np.minimum(first, 6)], np.nan)
    return df


def mask_outage(df, L):
    df = df.copy()
    for k in range(min(L, 7)):
        df[f"pm25_lag{k}"] = np.nan
    df["pm25_mean7"] = df[[f"pm25_lag{k}" for k in range(7)]].mean(axis=1) if L < 4 else np.nan
    return add_staleness(df)


def augment(df, frac=0.5):
    parts = [df]
    pick = df.sample(frac=frac, random_state=CFG.seed)
    for L, chunk in zip(OUTAGE_L, np.array_split(pick.index.to_numpy(), len(OUTAGE_L))):
        parts.append(mask_outage(df.loc[chunk], L))
    return pd.concat(parts, ignore_index=True)


S = add_staleness(S)
tr, va_full, te = (S[S["split"] == k].copy() for k in ("train", "val", "test"))
# disjoint halves of January 2015: early stopping vs conformal calibration (as in 07)
CAL_SPLIT = pd.Timestamp("2015-01-16")
va = va_full[va_full["target_day"] < CAL_SPLIT - pd.Timedelta(days=1)].copy()
va_cal = va_full[va_full["issue_day"] >= CAL_SPLIT].copy()
clim = tr.groupby("station", observed=True)["y"].mean()  # one training year only: no monthly climatology


def climatology(df):
    return df["station"].map(clim).astype(float).to_numpy()


FEATS = {"gbm_own": OWN_COLS + BASE_COLS + STALE, "gbm_net": OWN_COLS + NET_COLS + BASE_COLS + STALE}
models = {"gbm_own": GBM().fit(tr, va, FEATS["gbm_own"]), "gbm_net": GBM().fit(tr, va, FEATS["gbm_net"])}
tr_aug, va_aug = augment(tr), augment(va)
models["gbm_net_aug"] = GBM().fit(tr_aug, va_aug, FEATS["gbm_net"])


def predict_all(df):
    p = {"climatology": climatology(df)}
    p["persistence"] = np.where(df["last_valid_pm25"].isna(), p["climatology"], df["last_valid_pm25"])
    p["network_persistence"] = np.where(df["nb_mean_lag0"].notna(), df["nb_mean_lag0"], p["persistence"])
    for k, m in models.items():
        p[k] = m.predict(df)
    return p


def boot_skill(df, y, p, ref, n=a.n_boot):
    d = df["target_day"].to_numpy()
    ud = np.unique(d)
    pos = {k: np.where(d == k)[0] for k in ud}
    vals = [metrics.skill(y[idx], p[idx], ref[idx])
            for idx in (np.concatenate([pos[k] for k in rng.choice(ud, len(ud))]) for _ in range(n))]
    return np.quantile(vals, [0.025, 0.975])


scen = {"observed": te, **{f"outage_{L}d": mask_outage(te, L) for L in OUTAGE_L},
        "natural_outage": te[te["days_since_obs"] >= 1]}
rows, store = [], {}
for name, df in scen.items():
    y = df["y"].to_numpy()
    P = predict_all(df)
    store[name] = (df, P)
    for k, p in P.items():
        r = {"scenario": name, "model": k, "n": len(y), "MAE": metrics.mae(y, p),
             "skill_vs_persistence": metrics.skill(y, p, P["persistence"])}
        for sc in SCHEMES:
            r.update({f"{m}_{sc}": v for m, v in metrics.exceedance_scores(y, p, sc).items()})
        if k.startswith("gbm") and a.n_boot:
            r["skill_ci_lo"], r["skill_ci_hi"] = boot_skill(df, y, p, P["persistence"])
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(a.out / "aqi36_scenarios.csv", index=False)

# intervals (static) + files for 08
best = models["gbm_net_aug"]
cal = pd.concat([va_cal] + [mask_outage(va_cal, L) for L in OUTAGE_L], ignore_index=True)
cal_p = best.predict(cal)
cal_s = np.abs(np.log1p(cal["y"].to_numpy()) - np.log1p(cal_p))


def stale_bin(x):
    return np.select([x == 0, x <= 2, x <= 6], [0, 1, 2], 3)


q_pool = _q(cal_s, CFG.conformal_alpha)
keys_cal = stale_bin(cal["days_since_obs"].to_numpy()) * 10 + pm25_to_category(cal_p, "legacy_1999")
q_out = {k: _q(cal_s[keys_cal == k], CFG.conformal_alpha) for k in np.unique(keys_cal) if (keys_cal == k).sum() >= 50}
irows, tp = [], []
for name in ("observed", "outage_1d", "outage_3d", "outage_7d", "natural_outage"):
    df, P = store[name]
    p, y = P["gbm_net_aug"], df["y"].to_numpy()
    keys = stale_bin(df["days_since_obs"].to_numpy()) * 10 + pm25_to_category(p, "legacy_1999")
    for meth, q in (("pooled", np.full(len(p), q_pool)), ("outage_x_category", np.array([q_out.get(k, q_pool) for k in keys]))):
        lo, hi = np.expm1(np.log1p(p) - q), np.expm1(np.log1p(p) + q)
        irows.append({"scenario": name, "method": meth, "coverage": ((y >= lo) & (y <= hi)).mean(),
                      "median_width": float(np.median(hi - lo)), "n": len(y)})
    tp.append(pd.DataFrame({"scenario": name, "station": df["station"].astype(str).to_numpy(),
                            "target_day": df["target_day"].to_numpy(), "y": y, "p": p,
                            "persistence": P["persistence"], "days_since_obs": df["days_since_obs"].to_numpy()}))
pd.DataFrame(irows).to_csv(a.out / "aqi36_intervals.csv", index=False)
pd.DataFrame({"score": cal_s, "bin": stale_bin(cal["days_since_obs"].to_numpy()),
              "target_day": cal["target_day"].to_numpy()}).to_parquet(a.out / "cal_scores.parquet")
pd.concat(tp).to_parquet(a.out / "test_predictions.parquet")
info = {"stations": len(stations), "n_train": len(tr), "n_val_earlystop": len(va), "n_val_calibration": len(va_cal), "n_test": len(te),
        "natural_outage_share_test": float((te["days_since_obs"] >= 1).mean()),
        "daily_missing_share": float(wide.isna().mean().mean()),
        "test_unhealthy_share_legacy": float((te["y"] >= 65.5).mean())}
json.dump(info, open(a.out / "aqi36_info.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(json.dumps(info, indent=1))
print(res.pivot(index="model", columns="scenario", values="skill_vs_persistence").round(3).to_string())
print(res.pivot(index="model", columns="scenario", values="CSI_legacy_1999").round(3).to_string())
print(pd.DataFrame(irows).round(3).to_string())
