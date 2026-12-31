"""Leakage-safe sample construction.

A sample is (station s, issue time t, horizon h). Inputs use only data observed
at or before t. The target is PM2.5 at t+h. Rules enforced here:

1. Lags/rolling stats are pure backward shifts on a complete hourly grid, so no
   value after t enters a row's inputs.
2. Missing inputs stay NaN (LightGBM handles them) or are forward-filled from the
   past only, with a limit. No interpolation, no centred windows.
3. Samples whose target is missing are dropped; imputed targets are never scored.
4. Split membership is assigned in ``splits.py`` by issue time, with train rows
   whose target crosses a boundary removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG, Config


def complete_hourly_grid(df: pd.DataFrame, tz: str = CFG.timezone) -> pd.DataFrame:
    """Reindex each station to an unbroken hourly index so shifts mean hours."""
    out = []
    for st, g in df.groupby("station", sort=True):
        g = g.set_index("time").sort_index()
        g = g[~g.index.duplicated(keep="first")]
        idx = pd.date_range(g.index.min().floor("h"), g.index.max().ceil("h"), freq="h", tz=tz)
        g = g.reindex(idx)
        g["station"] = st
        g.index.name = "time"
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def _calendar(t: pd.Series) -> pd.DataFrame:
    hour, doy = t.dt.hour, t.dt.dayofyear
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "dow": t.dt.dayofweek,
        # Friday/Saturday weekend in Bangladesh.
        "weekend": t.dt.dayofweek.isin([4, 5]).astype(int),
        # Brick-kiln / dry season proxy (Nov-Apr).
        "dry_season": t.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int),
    }, index=t.index)


def build_samples(
    grid: pd.DataFrame,
    horizon: int,
    cfg: Config = CFG,
    exog_forecast_cols: list[str] | None = None,
    oracle_met: bool = False,
) -> pd.DataFrame:
    """Return one row per (station, issue time t) for a single horizon.

    exog_forecast_cols: columns already aligned so that the value at row t is a
        forecast VALID AT t+h and ISSUED AT OR BEFORE t (e.g. CAMS or NWP
        forecasts merged by the download scripts). They are copied as-is.
    oracle_met: if True, add OBSERVED meteorology at t+h. This is an upper-bound
        experiment only and must be labelled as such in the paper.
    """
    exog_forecast_cols = exog_forecast_cols or []
    rows = []
    for st, g in grid.groupby("station", sort=True):
        g = g.sort_values("time").reset_index(drop=True)
        feats = {"station": g["station"], "time": g["time"]}
        for v in cfg.pollutant_inputs + cfg.met_inputs:
            if v not in g:
                continue
            x = g[v]
            for L in cfg.lags_h:
                feats[f"{v}_lag{L}"] = x.shift(L)
            if v in cfg.pollutant_inputs:
                for w in cfg.rolling_windows_h:
                    r = x.rolling(w, min_periods=max(1, w // 2))
                    feats[f"{v}_mean{w}"] = r.mean()
                    feats[f"{v}_max{w}"] = r.max()
        # Lag needed by the seasonal-naive baseline for this horizon.
        sn_lag = 24 * int(np.ceil(horizon / 24)) - horizon
        feats.setdefault(f"{cfg.target}_lag{sn_lag}", g[cfg.target].shift(sn_lag))
        if "wd" in g and "ws" in g:
            rad = np.deg2rad(g["wd"])
            feats["u_lag0"] = -g["ws"] * np.sin(rad)
            feats["v_lag0"] = -g["ws"] * np.cos(rad)
        target_time = g["time"].shift(-horizon)
        cal = _calendar(target_time.fillna(g["time"] + pd.Timedelta(hours=horizon)))
        cal.columns = [f"tgt_{c}" for c in cal.columns]
        f = pd.DataFrame(feats)
        f = pd.concat([f, cal], axis=1)
        for c in exog_forecast_cols:
            f[c] = g[c]
        if oracle_met:
            for v in cfg.met_inputs:
                if v in g:
                    f[f"{v}_obs_at_target"] = g[v].shift(-horizon)
        f["target_time"] = target_time
        f["y"] = g[cfg.target].shift(-horizon)
        f["horizon"] = horizon
        rows.append(f)
    out = pd.concat(rows, ignore_index=True)
    out = out[out["y"].notna() & out[f"{cfg.target}_lag0"].notna()]
    out["station"] = out["station"].astype("category")
    return out.reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"time", "target_time", "y", "horizon"}
    return [c for c in df.columns if c not in drop]


def daily_means(grid: pd.DataFrame, col: str = "pm25", min_hours: int = 18) -> pd.DataFrame:
    """24-h mean per station-day (local), NaN if fewer than ``min_hours`` valid hours."""
    g = grid.assign(date=grid["time"].dt.tz_convert(CFG.timezone).dt.date)
    agg = g.groupby(["station", "date"], observed=True)[col].agg(["mean", "count"]).reset_index()
    agg.loc[agg["count"] < min_hours, "mean"] = np.nan
    return agg.rename(columns={"mean": f"{col}_daily"}).drop(columns="count")


def build_daily_samples(grid: pd.DataFrame, cfg: Config = CFG, min_hours: int = 18,
                        lags_d: tuple[int, ...] = (0, 1, 2, 3, 6, 7)) -> pd.DataFrame:
    """Next-day 24-h mean PM2.5 task (issue at end of day D, target = mean of D+1).

    This is the quantity AQI categories are defined on, so the early-warning
    results come from this table.
    """
    g = grid.assign(date=grid["time"].dt.tz_convert(cfg.timezone).dt.normalize())
    vars_ = [v for v in cfg.pollutant_inputs + cfg.met_inputs if v in g]
    cnt = g.groupby(["station", "date"], observed=True)[cfg.target].count()
    daily = g.groupby(["station", "date"], observed=True)[vars_].mean()
    daily.loc[cnt < min_hours, cfg.target] = np.nan
    daily = daily.reset_index()
    rows = []
    for st, d in daily.groupby("station", sort=True):
        d = d.set_index("date").asfreq("D")
        f = {"station": st, "time": d.index}
        for v in vars_:
            for L in lags_d:
                f[f"{v}_lag{L}"] = d[v].shift(L).to_numpy()
        tgt = d.index + pd.Timedelta(days=1)
        f["tgt_doy_sin"] = np.sin(2 * np.pi * tgt.dayofyear / 365.25)
        f["tgt_doy_cos"] = np.cos(2 * np.pi * tgt.dayofyear / 365.25)
        f["tgt_dow"] = tgt.dayofweek
        f["target_time"] = tgt
        f["y"] = d[cfg.target].shift(-1).to_numpy()
        rows.append(pd.DataFrame(f))
    out = pd.concat(rows, ignore_index=True)
    out = out[out["y"].notna() & out[f"{cfg.target}_lag0"].notna()].reset_index(drop=True)
    out["station"] = out["station"].astype("category")
    out["horizon"] = 24
    return out
