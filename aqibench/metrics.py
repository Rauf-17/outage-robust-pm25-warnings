"""Point, categorical, interval and significance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .aqi import category_names, pm25_to_category, unhealthy_threshold


def mae(y, p):
    return float(np.nanmean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.nanmean((np.asarray(y) - np.asarray(p)) ** 2)))


def skill(y, p, p_ref, fn=mae) -> float:
    """1 - err(model)/err(reference). >0 means better than the reference."""
    return 1.0 - fn(y, p) / fn(y, p_ref)


def per_category_mae(y, p, scheme="us_epa_2024") -> pd.Series:
    """MAE grouped by the OBSERVED category."""
    cat = pm25_to_category(y, scheme)
    names = category_names(scheme)
    err = np.abs(np.asarray(y) - np.asarray(p))
    s = pd.Series(err).groupby(cat).agg(["mean", "size"])
    s = s[s.index >= 0]
    s.index = [names[i] for i in s.index]
    return s.rename(columns={"mean": "MAE", "size": "n"})


def exceedance_scores(y, p, scheme="us_epa_2024", threshold_cat: int | None = None) -> dict:
    """POD, FAR, CSI, F1 for 'category >= threshold' events (default: Unhealthy)."""
    k = unhealthy_threshold(scheme) if threshold_cat is None else threshold_cat
    obs = pm25_to_category(y, scheme) >= k
    fc = pm25_to_category(p, scheme) >= k
    hits, misses = int(np.sum(obs & fc)), int(np.sum(obs & ~fc))
    fa = int(np.sum(~obs & fc))
    pod = hits / (hits + misses) if hits + misses else np.nan
    far = fa / (hits + fa) if hits + fa else np.nan
    csi = hits / (hits + misses + fa) if hits + misses + fa else np.nan
    f1 = 2 * hits / (2 * hits + misses + fa) if hits + misses + fa else np.nan
    return {"POD": pod, "FAR": far, "CSI": csi, "F1": f1, "events": hits + misses}


def interval_scores(y, lo, hi, scheme="us_epa_2024") -> pd.DataFrame:
    """Coverage and mean width overall and by observed category."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    cov = (y >= lo) & (y <= hi)
    width = hi - lo
    cat = pm25_to_category(y, scheme)
    names = category_names(scheme)
    rows = [{"category": "All", "coverage": cov.mean(), "width": width.mean(), "n": len(y)}]
    for k in np.unique(cat[cat >= 0]):
        m = cat == k
        rows.append({"category": names[k], "coverage": cov[m].mean(), "width": width[m].mean(), "n": int(m.sum())})
    return pd.DataFrame(rows)


def diebold_mariano(y, p1, p2, h: int = 1, power: int = 1) -> tuple[float, float]:
    """DM test with Harvey-Leybourne-Newbold small-sample correction.

    Negative statistic = forecast 1 is more accurate. Returns (stat, two-sided p).
    """
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    m = ~(np.isnan(y) | np.isnan(p1) | np.isnan(p2))
    d = np.abs(y[m] - p1[m]) ** power - np.abs(y[m] - p2[m]) ** power
    n = len(d)
    dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def block_bootstrap_ci(y, p, fn=mae, block: int = 168, n_boot: int = 1000, alpha=0.05, seed=0):
    """Moving-block bootstrap CI for a metric on one hourly series."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block), nb)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        vals.append(fn(y[idx], p[idx]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
