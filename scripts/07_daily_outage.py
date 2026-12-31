"""Next-day PM2.5 warnings when a station's own monitor is offline.

Experiments (all on the cleaned CAMS-BD hourly file, no external data):
  A. Next-day daily-mean forecasts: persistence, climatology, LightGBM (own inputs),
     LightGBM + network inputs, LightGBM + network inputs + outage-augmented training.
  B. Outage stress test: at issue time the station's own PM2.5/pollutant record is
     missing for L = 1, 3, 7 days (simulated on test days), plus natural outages.
  C. Prediction intervals: pooled split conformal vs outage-conditional Mondrian
     conformal (bins: days since last own observation x predicted category).
  D. Unseen stations: Rajshahi and DoE Agargaon (no training data) + leave-one-station-out.
  E. Leakage check: random 5-fold CV vs the chronological split, same model and features.

Usage: python scripts/07_daily_outage.py --data data/processed/camsbd_hourly.parquet --out results/daily
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aqibench import metrics  # noqa: E402
from aqibench.aqi import category_names, pm25_to_category, unhealthy_threshold  # noqa: E402
from aqibench.conformal import _q  # noqa: E402
from aqibench.config import CFG  # noqa: E402
from aqibench.models import GBM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--exclude-reconstructed", action="store_true",
                help="sensitivity run: drop rows whose timestamps were rebuilt by position")
ap.add_argument("--n-boot", type=int, default=500)
ap.add_argument("--max-lag", type=int, default=7, help="own PM2.5 lags 0..max_lag-1 as inputs (14 = same window as the GRU)")
ap.add_argument("--quick", action="store_true", help="skip leave-one-station-out and the leakage check")
ap.add_argument("--cal-split", default="2022-07-01",
                help="validation rows before this date early-stop the models; rows on/after it calibrate intervals")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(CFG.seed)
TZ = CFG.timezone
SCHEMES = ("legacy_1999", "us_epa_2024")
OUTAGE_L = (1, 3, 7)
OWN_POLL = ["pm25", "pm10", "no2", "co", "o3", "so2"]
MET = ["temp", "rh", "ws", "rain", "pressure"]

# ---------------------------------------------------------------- daily table
h = pd.read_parquet(a.data)
if a.exclude_reconstructed:
    h = h[~h["ts_reconstructed"].astype(bool)]
h["day"] = h["time"].dt.tz_convert(TZ).dt.tz_localize(None).dt.floor("D")
# Hour-ending convention: 24:00 belongs to the previous day.
h.loc[h["time"].dt.hour == 0, "day"] -= pd.Timedelta(days=1)
cnt = h.groupby(["station", "day"])["pm25"].count()
daily = h.groupby(["station", "day"])[OWN_POLL + MET].mean()
daily.loc[cnt < 18, "pm25"] = np.nan
wide = daily["pm25"].unstack("station").asfreq("D")
stations = list(wide.columns)
days = wide.index


def split_of(d):
    if d < pd.Timestamp(CFG.train_start) or d >= pd.Timestamp(CFG.test_end):
        return "none"
    if d < pd.Timestamp(CFG.train_end):
        return "train"
    if d < pd.Timestamp(CFG.val_end):
        return "val"
    return "test"


# Neighbours: top-3 stations by training-period correlation of daily PM2.5 (no coordinates needed).
train_wide = wide[(wide.index >= CFG.train_start) & (wide.index < CFG.train_end)]
corr = train_wide.corr(min_periods=200)
neigh = {}
for s in stations:
    c = corr[s].drop(s).dropna().sort_values(ascending=False)
    if len(c) < 3:  # station without training overlap: fall back to the whole network
        neigh[s] = [x for x in stations if x != s]
    else:
        neigh[s] = list(c.index[:3])
json.dump(neigh, open(a.out / "neighbours.json", "w"), indent=1)


def station_frame(s):
    d = daily.loc[s].reindex(days)
    f = pd.DataFrame(index=days)
    for L in range(max(7, a.max_lag)):
        f[f"pm25_lag{L}"] = d["pm25"].shift(L)
    f["pm25_mean7"] = d["pm25"].rolling(7, min_periods=4).mean()
    for v in OWN_POLL[1:]:
        f[f"{v}_lag0"] = d[v]
        f[f"{v}_lag1"] = d[v].shift(1)
    for v in MET:
        f[f"{v}_lag0"] = d[v]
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
    f["y"] = d["pm25"].shift(-1)
    f["station"] = s
    f["issue_day"] = days
    f["target_day"] = tgt
    return f


S = pd.concat([station_frame(s) for s in stations], ignore_index=True)
S["station"] = pd.Categorical(S["station"], categories=stations)
S["split"] = S["issue_day"].map(split_of)
# A training row's target must stay inside training (one-day gap at each boundary).
S.loc[(S["split"] == "train") & (S["target_day"] >= pd.Timestamp(CFG.train_end)), "split"] = "none"
S.loc[(S["split"] == "val") & (S["target_day"] >= pd.Timestamp(CFG.val_end)), "split"] = "none"
S = S[S["y"].notna() & (S["split"] != "none")].reset_index(drop=True)

OWN_COLS = [c for c in S.columns if any(c.startswith(p) for p in OWN_POLL)]
NET_COLS = [c for c in S.columns if c.startswith(("nb_", "net_"))]
BASE_COLS = [c for c in S.columns if c.startswith(("tgt_",)) or c.split("_lag")[0] in MET] + ["station"]


def add_staleness(df):
    """Days since the station's own last valid daily PM2.5 at issue time, and that value."""
    lags = df[[f"pm25_lag{L}" for L in range(7)]].to_numpy()
    valid = ~np.isnan(lags)
    first = np.where(valid.any(axis=1), valid.argmax(axis=1), 7)
    last_val = np.where(first < 7, lags[np.arange(len(df)), np.minimum(first, 6)], np.nan)
    df = df.copy()
    df["days_since_obs"] = first
    df["last_valid_pm25"] = last_val
    return df


def mask_outage(df, L):
    """Simulate an own-monitor outage covering the last L days (issue day included)."""
    df = df.copy()
    for k in range(min(L, 7)):
        df[f"pm25_lag{k}"] = np.nan
    if L >= 1:
        for v in OWN_POLL[1:]:
            df[f"{v}_lag0"] = np.nan
    if L >= 2:
        for v in OWN_POLL[1:]:
            df[f"{v}_lag1"] = np.nan
    df["pm25_mean7"] = df[[f"pm25_lag{k}" for k in range(7)]].mean(axis=1) if L < 4 else np.nan
    for v in MET:  # the whole station is down: its weather sensors too
        df[f"{v}_lag0"] = np.nan
    return add_staleness(df)


S = add_staleness(S)
tr, va_full, te = (S[S["split"] == k].copy() for k in ("train", "val", "test"))
# Early stopping and conformal calibration use disjoint halves of 2022 (no reuse of the same rows).
_cs = pd.Timestamp(a.cal_split)
va = va_full[va_full["target_day"] < _cs - pd.Timedelta(days=1)].copy()  # 1-day gap
va_cal = va_full[va_full["issue_day"] >= _cs].copy()
seen = set(tr["station"].astype(str))
te_seen = te[te["station"].astype(str).isin(seen)]
te_unseen = te[~te["station"].astype(str).isin(seen)]

STALE = ["days_since_obs", "last_valid_pm25"]
FEATS = {
    "gbm_own": OWN_COLS + BASE_COLS + STALE,
    "gbm_net": OWN_COLS + NET_COLS + BASE_COLS + STALE,
}


def augment(df, frac=0.5):
    """Outage-augmented copy: a random half of rows gets an outage of 1, 3 or 7 days."""
    parts = [df]
    pick = df.sample(frac=frac, random_state=CFG.seed)
    for L, chunk in zip(OUTAGE_L, np.array_split(pick.index.to_numpy(), len(OUTAGE_L))):
        parts.append(mask_outage(df.loc[chunk], L))
    return pd.concat(parts, ignore_index=True)


clim = tr.assign(m=tr["target_day"].dt.month).groupby(["station", "m"], observed=True)["y"].mean()


def climatology(df):
    idx = pd.MultiIndex.from_arrays([df["station"], df["target_day"].dt.month])
    out = clim.reindex(idx).to_numpy()
    glob = tr.assign(m=tr["target_day"].dt.month).groupby("m")["y"].mean()
    fb = df["target_day"].dt.month.map(glob).to_numpy()
    return np.where(np.isnan(out), fb, out)


models = {}
models["gbm_own"] = GBM().fit(tr, va, FEATS["gbm_own"])
models["gbm_net"] = GBM().fit(tr, va, FEATS["gbm_net"])
tr_aug, va_aug = augment(tr), augment(va)
models["gbm_net_aug"] = GBM().fit(tr_aug, va_aug, FEATS["gbm_net"])
models["gbm_net_aug_nostation"] = GBM(use_station=False).fit(tr_aug, va_aug, FEATS["gbm_net"])
models["gbm_net_nostation"] = GBM(use_station=False).fit(tr, va, FEATS["gbm_net"])

# Scaled-neighbour persistence: neighbours' mean today times the station/neighbour ratio learnt in training.
_r = tr.groupby("station", observed=True).apply(lambda g: np.nanmedian(g["pm25_lag0"] / g["nb_mean_lag0"]))
nb_ratio = _r.replace([np.inf, -np.inf], np.nan).fillna(1.0)


# ---------------------------------------------------------------- impute-then-forecast baselines
# Causal imputation of the station's missing own PM2.5 lags at issue time, then the model trained
# on complete inputs (gbm_net). (1) LOCF: last own observation carried forward (the forecast-edge
# behaviour of linear interpolation); if no own value in lags 0-6, the latest own value 7-30 days back.
# (2) Spatial regression: per station, log PM2.5 ~ log neighbour mean + log network median on the
# same day, fitted on training days, applied to the missing day.
_lw = np.log(wide.clip(lower=1))
_nbm = pd.DataFrame({s: wide[neigh[s]].mean(axis=1) for s in stations})
_med = pd.DataFrame({s: wide.drop(columns=s).median(axis=1) for s in stations})
est_wide = pd.DataFrame(index=days, columns=stations, dtype=float)
for s in stations:
    X1, X2, yy = np.log(_nbm[s].clip(lower=1)), np.log(_med[s].clip(lower=1)), _lw[s]
    ok = yy.notna() & X1.notna() & X2.notna() & (days < pd.Timestamp(CFG.train_end))
    if ok.sum() < 100:
        continue
    A = np.column_stack([np.ones(ok.sum()), X1[ok], X2[ok]])
    coef, *_ = np.linalg.lstsq(A, yy[ok].to_numpy(), rcond=None)
    est_wide[s] = np.exp(coef[0] + coef[1] * X1 + coef[2] * X2)
_far = {s: wide[s] for s in stations}


def impute_lags(df, method):
    df = df.copy()
    lags = df[[f"pm25_lag{k}" for k in range(7)]].to_numpy(dtype=float)
    st = df["station"].astype(str).to_numpy()
    iss = pd.to_datetime(df["issue_day"]).to_numpy()
    out = lags.copy()
    for i in np.where(np.isnan(lags).any(axis=1))[0]:
        row = lags[i]
        far = np.nan
        if np.isnan(row).all():
            w = _far[st[i]].loc[pd.Timestamp(iss[i]) - pd.Timedelta(days=30): pd.Timestamp(iss[i]) - pd.Timedelta(days=7)].dropna()
            far = w.iloc[-1] if len(w) else np.nan
        for k in np.where(np.isnan(row))[0]:
            v = np.nan
            if method == "reg":
                d = pd.Timestamp(iss[i]) - pd.Timedelta(days=int(k))
                v = est_wide.at[d, st[i]] if d in est_wide.index else np.nan
            if np.isnan(v):  # LOCF: nearest older valid lag, else nearest newer, else far value
                older = [j for j in range(k + 1, 7) if not np.isnan(row[j])]
                newer = [j for j in range(k - 1, -1, -1) if not np.isnan(row[j])]
                v = row[older[0]] if older else (row[newer[0]] if newer else far)
            out[i, k] = v
    for k in range(7):
        df[f"pm25_lag{k}"] = out[:, k]
    df["pm25_mean7"] = np.nanmean(out, axis=1)
    df["days_since_obs"] = np.where(np.isnan(out[:, 0]), 7, 0)
    df["last_valid_pm25"] = out[:, 0]
    return df


def predict_all(df):
    p = {"persistence": df["last_valid_pm25"].to_numpy(), "climatology": climatology(df)}
    p["persistence"] = np.where(np.isnan(p["persistence"]), p["climatology"], p["persistence"])
    p["network_persistence"] = np.where(df["nb_mean_lag0"].notna(), df["nb_mean_lag0"], p["persistence"])
    ratio = df["station"].map(nb_ratio).astype(float).fillna(1.0).to_numpy()
    p["scaled_neighbour"] = np.where(df["nb_mean_lag0"].notna(), df["nb_mean_lag0"] * ratio, p["persistence"])
    # Seasonal naive (weekly): the own value 7 days before the target day = lag 6 at issue time.
    p["seasonal_naive_7d"] = np.where(df["pm25_lag6"].notna(), df["pm25_lag6"], p["persistence"])
    for k, m in models.items():
        p[k] = m.predict(df)
    if (df["days_since_obs"] > 0).any() or df[[f"pm25_lag{k}" for k in range(7)]].isna().any().any():
        for meth in ("locf", "reg"):
            p[f"impute_{meth}_gbm_net"] = models["gbm_net"].predict(impute_lags(df, meth))
    else:
        p["impute_locf_gbm_net"] = p["impute_reg_gbm_net"] = p["gbm_net"]
    return p


def score(y, p, ref):
    r = {"n": len(y), "MAE": metrics.mae(y, p), "RMSE": metrics.rmse(y, p), "skill_vs_persistence": metrics.skill(y, p, ref)}
    for sc in SCHEMES:
        e = metrics.exceedance_scores(y, p, sc)
        r.update({f"{k}_{sc}": v for k, v in e.items()})
    vu = metrics.exceedance_scores(y, p, "legacy_1999", threshold_cat=4)  # Very Unhealthy or worse
    r.update({f"{k}_VU_legacy_1999": v for k, v in vu.items()})
    return r


def boot_skill(df, y, p, ref, n=a.n_boot):
    """Day-cluster bootstrap CI for skill vs persistence."""
    d = df["target_day"].to_numpy()
    ud = np.unique(d)
    pos = {k: np.where(d == k)[0] for k in ud}
    vals = []
    for _ in range(n):
        idx = np.concatenate([pos[k] for k in rng.choice(ud, len(ud))])
        vals.append(metrics.skill(y[idx], p[idx], ref[idx]))
    return np.quantile(vals, [0.025, 0.975])


rows = []
scenarios = {"observed": te_seen}
for L in OUTAGE_L:
    scenarios[f"outage_{L}d"] = mask_outage(te_seen, L)
scenarios["natural_outage"] = te_seen[te_seen["days_since_obs"] >= 1]
scenarios["unseen_stations"] = te_unseen
preds_store = {}
for name, df in scenarios.items():
    if not len(df):
        continue
    y = df["y"].to_numpy()
    P = predict_all(df)
    if name == "unseen_stations":  # station id is unknown to the model for these
        for k in ("gbm_own", "gbm_net", "gbm_net_aug"):
            P.pop(k)
        P.pop("scaled_neighbour")  # needs a training ratio
        for k in ("impute_locf_gbm_net", "impute_reg_gbm_net"):
            P.pop(k, None)
    preds_store[name] = (df, P)
    for k, p in P.items():
        r = {"scenario": name, "model": k, **score(y, p, P["persistence"])}
        if k.startswith(("gbm", "impute")) and a.n_boot:
            lo, hi = boot_skill(df, y, p, P["persistence"])
            r.update({"skill_ci_lo": lo, "skill_ci_hi": hi})
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(a.out / "daily_scenarios.csv", index=False)

# Per-category MAE (observed category of the target day), data present and 7-day outage
pc = []
for scn in ("observed", "outage_7d"):
    df0, P0 = preds_store[scn]
    for k in ("persistence", "seasonal_naive_7d", "climatology", "scaled_neighbour", "gbm_net", "gbm_net_aug"):
        for sc in SCHEMES:
            t = metrics.per_category_mae(df0["y"].to_numpy(), P0[k], sc).reset_index(names="category")
            pc.append(t.assign(model=k, scheme=sc, scenario=scn))
pd.concat(pc).to_csv(a.out / "daily_per_category.csv", index=False)

# ---------------------------------------------------------------- C. intervals
best = models["gbm_net_aug"]
cal = pd.concat([va_cal] + [mask_outage(va_cal, L) for L in OUTAGE_L], ignore_index=True)
cal_s = np.abs(np.log1p(cal["y"]) - np.log1p(best.predict(cal)))


def stale_bin(x):
    return np.select([x == 0, x <= 2, x <= 6], [0, 1, 2], 3)


def mondrian_keys(df, p):
    return stale_bin(df["days_since_obs"].to_numpy()) * 10 + pm25_to_category(p, "legacy_1999")


q_pool = _q(cal_s.to_numpy(), CFG.conformal_alpha)
cal_keys = mondrian_keys(cal, best.predict(cal))
q_cat = {}
cat_only = pm25_to_category(best.predict(cal), "legacy_1999")
for k in np.unique(cat_only):
    m = cat_only == k
    q_cat[k] = _q(cal_s[m].to_numpy(), CFG.conformal_alpha) if m.sum() >= 50 else q_pool
q_out = {}
for k in np.unique(cal_keys):
    m = cal_keys == k
    q_out[k] = _q(cal_s[m].to_numpy(), CFG.conformal_alpha) if m.sum() >= 50 else q_cat.get(k % 10, q_pool)

irows = []
names = category_names("legacy_1999")
for name in ("observed", "outage_1d", "outage_3d", "outage_7d", "natural_outage"):
    if name not in preds_store:
        continue
    df, P = preds_store[name]
    p = P["gbm_net_aug"]
    y = df["y"].to_numpy()
    cat_p = pm25_to_category(p, "legacy_1999")
    keys = mondrian_keys(df, p)
    for meth, q in (("pooled", np.full(len(p), q_pool)),
                    ("category", np.array([q_cat.get(k, q_pool) for k in cat_p])),
                    ("outage_x_category", np.array([q_out.get(k, q_cat.get(k % 10, q_pool)) for k in keys]))):
        lo, hi = np.expm1(np.log1p(p) - q), np.expm1(np.log1p(p) + q)
        cov = (y >= lo) & (y <= hi)
        obs_cat = pm25_to_category(y, "legacy_1999")
        irows.append({"scenario": name, "method": meth, "category": "All", "coverage": cov.mean(),
                      "median_width": float(np.median(hi - lo)), "n": len(y)})
        for c in np.unique(obs_cat[obs_cat >= 0]):
            m = obs_cat == c
            irows.append({"scenario": name, "method": meth, "category": names[c], "coverage": cov[m].mean(),
                          "median_width": float(np.median((hi - lo)[m])), "n": int(m.sum())})
pd.DataFrame(irows).to_csv(a.out / "daily_intervals.csv", index=False)

# Save what the online (adaptive) interval script needs: calibration scores and test predictions.
pd.DataFrame({"score": cal_s.to_numpy(), "bin": stale_bin(cal["days_since_obs"].to_numpy()),
              "target_day": cal["target_day"].to_numpy()}).to_parquet(a.out / "cal_scores.parquet")
tp = []
for name in ("observed", "outage_1d", "outage_3d", "outage_7d", "natural_outage"):
    if name in preds_store:
        df, P = preds_store[name]
        tp.append(pd.DataFrame({"scenario": name, "station": df["station"].astype(str).to_numpy(),
                                "target_day": df["target_day"].to_numpy(), "y": df["y"].to_numpy(),
                                "p": P["gbm_net_aug"], "persistence": P["persistence"],
                                "days_since_obs": df["days_since_obs"].to_numpy(),
                                **{f"pred_{k}": v for k, v in P.items()}}))
pd.concat(tp).to_parquet(a.out / "test_predictions.parquet")

# ---------------------------------------------------------------- D. leave-one-station-out
if a.quick:
    sys.exit(0)
lrows = []
for s in sorted(seen):
    trs, vas = tr_aug[tr_aug["station"] != s], va_aug[va_aug["station"] != s]
    tes = te_seen[te_seen["station"] == s]
    if len(tes) < 100:
        continue
    m = GBM(use_station=False).fit(trs, vas, FEATS["gbm_net"])
    y = tes["y"].to_numpy()
    p = m.predict(tes)
    ref = np.where(tes["last_valid_pm25"].isna(), climatology(tes), tes["last_valid_pm25"])
    lrows.append({"held_out": s, "n": len(y), "MAE": metrics.mae(y, p), "skill_vs_persistence": metrics.skill(y, p, ref),
                  "MAE_in_network": metrics.mae(y, models["gbm_net_aug"].predict(tes))})
pd.DataFrame(lrows).to_csv(a.out / "daily_loso.csv", index=False)

# ---------------------------------------------------------------- E. leakage check
from sklearn.model_selection import KFold  # noqa: E402

allr = S[S["split"].isin(["train", "val", "test"])].reset_index(drop=True)
krows = []
kf = KFold(5, shuffle=True, random_state=CFG.seed)
pk = np.full(len(allr), np.nan)
for itr, ite in kf.split(allr):
    fit, stop = allr.iloc[itr], allr.iloc[itr].sample(frac=0.1, random_state=1)
    m = GBM().fit(fit.drop(stop.index), stop, FEATS["gbm_net"])
    pk[ite] = m.predict(allr.iloc[ite])
y = allr["y"].to_numpy()
r2 = lambda yy, pp: 1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2)  # noqa: E731
krows.append({"protocol": "random 5-fold (all years)", "MAE": metrics.mae(y, pk), "R2": r2(y, pk), "n": len(y)})
yt, pt = te_seen["y"].to_numpy(), models["gbm_net"].predict(te_seen)
krows.append({"protocol": "chronological (test 2023-2024)", "MAE": metrics.mae(yt, pt), "R2": r2(yt, pt), "n": len(yt)})
mt = allr["split"].eq("test") & allr["station"].astype(str).isin(seen)
krows.append({"protocol": "random 5-fold, scored on 2023-2024 rows only", "MAE": metrics.mae(y[mt], pk[mt]),
              "R2": r2(y[mt], pk[mt]), "n": int(mt.sum())})
pd.DataFrame(krows).to_csv(a.out / "daily_leakage.csv", index=False)

# ---------------------------------------------------------------- summary
info = {"n_train": len(tr), "n_val_earlystop": len(va), "n_val_calibration": len(va_cal), "n_cal_with_outage_copies": len(cal), "n_test_seen": len(te_seen), "n_test_unseen": len(te_unseen),
        "stations_seen": sorted(seen), "stations_unseen": sorted(set(te_unseen["station"].astype(str))),
        "natural_outage_share_test": float((te_seen["days_since_obs"] >= 1).mean()),
        "q_pool": q_pool, "exclude_reconstructed": a.exclude_reconstructed}
json.dump(info, open(a.out / "daily_info.json", "w"), indent=1, default=str)
imp = pd.Series(models["gbm_net_aug"].model_.feature_importance("gain"), index=models["gbm_net_aug"].cols_)
(imp / imp.sum()).sort_values(ascending=False).head(25).to_csv(a.out / "daily_importance.csv")
print(json.dumps(info, indent=1, default=str))
print(res.pivot(index="model", columns="scenario", values="MAE").round(2).to_string())
print(res.pivot(index="model", columns="scenario", values="skill_vs_persistence").round(3).to_string())
print(pd.DataFrame(krows).to_string())
