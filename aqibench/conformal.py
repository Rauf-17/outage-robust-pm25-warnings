"""Split and category-conditional (Mondrian) conformal intervals.

Calibration residuals come from the validation split only. The Mondrian variant
calibrates separately within each PREDICTED category, targeting the uneven
per-category coverage reported by earlier Bangladesh work.
Residuals are computed on log1p scale so intervals widen with concentration.
"""
from __future__ import annotations

import numpy as np

from .aqi import pm25_to_category


def _q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return np.inf
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


class SplitConformal:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def fit(self, y_cal, p_cal) -> "SplitConformal":
        self.q_ = _q(np.abs(np.log1p(y_cal) - np.log1p(p_cal)), self.alpha)
        return self

    def predict(self, p):
        lp = np.log1p(np.asarray(p))
        return np.clip(np.expm1(lp - self.q_), 0, None), np.expm1(lp + self.q_)


class MondrianConformal(SplitConformal):
    def __init__(self, alpha: float = 0.1, scheme: str = "us_epa_2024", min_n: int = 50):
        super().__init__(alpha)
        self.scheme, self.min_n = scheme, min_n

    def fit(self, y_cal, p_cal) -> "MondrianConformal":
        y_cal, p_cal = np.asarray(y_cal), np.asarray(p_cal)
        s = np.abs(np.log1p(y_cal) - np.log1p(p_cal))
        cat = pm25_to_category(p_cal, self.scheme)
        self.q_ = _q(s, self.alpha)  # pooled fallback for sparse categories
        self.qk_ = {int(k): (_q(s[cat == k], self.alpha) if (cat == k).sum() >= self.min_n else self.q_)
                    for k in np.unique(cat[cat >= 0])}
        return self

    def predict(self, p):
        p = np.asarray(p)
        cat = pm25_to_category(p, self.scheme)
        q = np.array([self.qk_.get(int(k), self.q_) for k in cat])
        lp = np.log1p(p)
        return np.clip(np.expm1(lp - q), 0, None), np.expm1(lp + q)
