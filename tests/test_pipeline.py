"""Synthetic end-to-end checks: parser, leakage guards, metrics. Run: python -m pytest tests -q"""
import numpy as np
import pandas as pd

from aqibench import aqi, camsbd, features, metrics, models, splits
from aqibench.conformal import MondrianConformal
from aqibench.config import CFG


def synthetic(n_days=900, stations=("a", "b", "c"), start="2020-06-01"):
    rng = np.random.default_rng(0)
    t = pd.date_range(start, periods=24 * n_days, freq="h", tz=CFG.timezone)
    out = []
    for i, st in enumerate(stations):
        season = 60 + 50 * np.cos(2 * np.pi * (t.dayofyear - 15) / 365.25)
        diurnal = 15 * np.cos(2 * np.pi * (t.hour - 21) / 24)
        noise = np.zeros(len(t))
        for k in range(1, len(t)):
            noise[k] = 0.9 * noise[k - 1] + rng.normal(0, 8)
        pm = np.clip(season + diurnal + noise + 10 * i, 1, None)
        out.append(pd.DataFrame({"station": st, "time": t, "pm25": pm, "pm10": pm * 1.8,
                                 "temp": 25 + 5 * np.sin(2 * np.pi * t.dayofyear / 365), "rh": 70.0,
                                 "ws": 2.0, "wd": 180.0}))
    return pd.concat(out, ignore_index=True)


def test_aqi_breakpoints():
    assert aqi.pm25_to_aqi([9.0])[0] == 50
    assert aqi.pm25_to_aqi([35.4])[0] == 100
    assert aqi.pm25_to_category([55.5])[0] == aqi.unhealthy_threshold()
    # Legacy 1999 table (DoE/literature reference)
    assert list(aqi.pm25_to_aqi([15.4, 40.4, 65.4, 150.4, 250.4], "legacy_1999")) == [50, 100, 150, 200, 300]
    assert aqi.category_names("legacy_1999")[aqi.pm25_to_category([65.5], "legacy_1999")[0]] == "Unhealthy"
    assert aqi.pm25_to_category([400], "legacy_1999")[0] == len(aqi.category_names("legacy_1999")) - 1


def test_no_future_in_features_and_split_guard():
    df = synthetic()
    grid = features.complete_hourly_grid(df)
    s = features.build_samples(grid, 24)
    # Changing a future value must not change any input at time t.
    t0 = s["time"].iloc[5000]
    grid2 = grid.copy()
    grid2.loc[grid2["time"] > t0, "pm25"] = -999
    s2 = features.build_samples(grid2, 24)
    cols = [c for c in features.feature_columns(s) if c.startswith("pm25")]
    r1 = s[(s["time"] == t0) & (s["station"] == "a")][cols].to_numpy()
    r2 = s2[(s2["time"] == t0) & (s2["station"] == "a")][cols].to_numpy()
    assert np.allclose(r1, r2, equal_nan=True)
    cfg = CFG.__class__(train_start="2020-06-01", train_end="2021-06-01", val_start="2021-06-01",
                        val_end="2022-01-01", test_start="2022-01-01", test_end="2023-01-01")
    lab = splits.assign_split(s, cfg)
    assert (s.loc[lab == "train", "target_time"] < pd.Timestamp("2021-06-01", tz=CFG.timezone)).all()
    assert (s.loc[lab == "val", "target_time"] < pd.Timestamp("2022-01-01", tz=CFG.timezone)).all()


def test_models_beat_nothing_silly():
    df = synthetic()
    grid = features.complete_hourly_grid(df)
    s = features.build_samples(grid, 24)
    cfg = CFG.__class__(train_start="2020-06-01", train_end="2021-06-01", val_start="2021-06-01",
                        val_end="2022-01-01", test_start="2022-01-01", test_end="2023-01-01")
    lab = splits.assign_split(s, cfg)
    tr, va, te = (s[lab == k] for k in ("train", "val", "test"))
    g = models.GBM(params={"num_leaves": 15}).fit(tr, va, features.feature_columns(s))
    p = g.predict(te)
    assert metrics.mae(te["y"], p) < metrics.mae(te["y"], models.persistence(te))
    assert np.isfinite(models.seasonal_naive(te)).mean() > 0.9
    cp = MondrianConformal(0.1).fit(va["y"].to_numpy(), g.predict(va))
    lo, hi = cp.predict(p)
    cov = ((te["y"] >= lo) & (te["y"] <= hi)).mean()
    assert 0.8 < cov < 0.98
    d = features.build_daily_samples(grid)
    assert d["y"].notna().all() and len(d) > 1000


def test_parser_handles_real_layouts():
    old = pd.DataFrame({
        "Location": ["Savar", "Savar", "Savar", "Narayonganj", "Savar"],
        "Date": [None, "41214", "02/01/2016", "44551.041666666664", "41214"],
        "Time": [None, "01:00", "24:00", "8.7", "12/31/1899 10:00:00 PM"],
        "SO2": ["ppb", "1", "1", "5.46", "1"], "NO": ["ppb", "2", "2", "2.14", "2"],
        "NO2": ["ppb", "3", "3", "7.56", "3"], "NOX": ["ppb", "5", "5", "0.9", "5"],
        "CO": ["ppm", "0.5", "0.5", "1.06", "0.5"], "O3": ["ppb", "4", "4", "258.3", "4"],
        "PM2.5": ["ug/m3", "50", "60", "319.27", "70"], "PM10": ["ug/m3", "90", "100", "2.91", "110"],
    })
    df, st = camsbd.standardize(old, "old.xlsx")
    assert st["unit_or_header_rows"] == 1 and len(df) == 4
    assert set(df["station"]) == {"savar", "narayanganj"}
    t = df.set_index("pm25")["time"]
    assert t[50] == pd.Timestamp("2012-11-01 01:00") and t[60] == pd.Timestamp("2016-01-03 00:00")
    assert t[70] == pd.Timestamp("2012-11-01 22:00")
    shifted = df[df["station"] == "narayanganj"].iloc[0]
    assert shifted["so2"] == 8.7 and shifted["nox"] == 7.56 and shifted["pm25"] == 258.3


def test_dm_sign():
    rng = np.random.default_rng(1)
    y = rng.normal(size=2000)
    stat, p = metrics.diebold_mariano(y, y + rng.normal(0, .1, 2000), y + rng.normal(0, 1, 2000))
    assert stat < 0 and p < 0.01
