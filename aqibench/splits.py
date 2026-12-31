"""Chronological, leakage-safe splits."""
from __future__ import annotations

from typing import Iterator

import pandas as pd

from .config import CFG, Config


def _ts(s: str, tz: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=tz)


def assign_split(samples: pd.DataFrame, cfg: Config = CFG) -> pd.Series:
    """Label each sample train / val / test / drop by ISSUE time.

    A train sample whose TARGET time reaches into validation is dropped (same for
    val -> test), so no training label lies inside a later evaluation period.
    """
    tz = cfg.timezone
    t, tt = samples["time"], samples["target_time"]
    lab = pd.Series("drop", index=samples.index)
    tr = (t >= _ts(cfg.train_start, tz)) & (tt < _ts(cfg.train_end, tz))
    va = (t >= _ts(cfg.val_start, tz)) & (tt < _ts(cfg.val_end, tz))
    te = (t >= _ts(cfg.test_start, tz)) & (t < _ts(cfg.test_end, tz))
    lab[tr], lab[va], lab[te] = "train", "val", "test"
    return lab


def rolling_origin(samples: pd.DataFrame, years: list[int], cfg: Config = CFG,
                   val_months: int = 12) -> Iterator[tuple[int, pd.Index, pd.Index, pd.Index]]:
    """Expanding-window folds: train up to year Y-1 minus a validation year, test on Y."""
    tz = cfg.timezone
    for y in years:
        test_lo, test_hi = _ts(f"{y}-01-01", tz), _ts(f"{y + 1}-01-01", tz)
        val_lo = test_lo - pd.DateOffset(months=val_months)
        t, tt = samples["time"], samples["target_time"]
        tr = samples.index[(t >= _ts(cfg.train_start, tz)) & (tt < val_lo)]
        va = samples.index[(t >= val_lo) & (tt < test_lo)]
        te = samples.index[(t >= test_lo) & (t < test_hi)]
        yield y, tr, va, te


def leave_one_station_out(samples: pd.DataFrame, split: pd.Series) -> Iterator[tuple[str, pd.Index, pd.Index]]:
    """Train on all other stations (train period), test on the held-out station (test period)."""
    for st in samples["station"].cat.categories:
        is_st = samples["station"] == st
        tr = samples.index[(split == "train") & ~is_st]
        te = samples.index[(split == "test") & is_st]
        if len(te):
            yield st, tr, te
