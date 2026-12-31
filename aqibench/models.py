"""Reference forecasts and the gradient-boosting model.

Every learned model is compared with these baselines:
  persistence      y_hat(t+h) = y(t)
  seasonal_naive   y_hat(t+h) = y(t+h-24k), smallest k with t+h-24k <= t
  climatology      train-period mean by station x month x hour-of-day
  cams_raw         Copernicus CAMS forecast valid at t+h, issued <= t (if merged)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG, Config


def persistence(samples: pd.DataFrame, cfg: Config = CFG) -> np.ndarray:
    return samples[f"{cfg.target}_lag0"].to_numpy()


def seasonal_naive(samples: pd.DataFrame, cfg: Config = CFG) -> np.ndarray:
    h = int(samples["horizon"].iloc[0])
    k = int(np.ceil(h / 24))
    lag = 24 * k - h  # hours before t
    col = f"{cfg.target}_lag{lag}"
    if col not in samples:
        raise KeyError(f"{col} missing: add lag {lag} to cfg.lags_h for horizon {h}")
    return samples[col].to_numpy()


class Climatology:
    def fit(self, train: pd.DataFrame) -> "Climatology":
        tt = train["target_time"]
        key = pd.DataFrame({"station": train["station"].astype(str),
                            "month": tt.dt.month, "hour": tt.dt.hour, "y": train["y"]})
        self.table_ = key.groupby(["station", "month", "hour"])["y"].mean()
        self.station_ = key.groupby("station")["y"].mean()
        self.global_ = float(key["y"].mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        tt = df["target_time"]
        idx = pd.MultiIndex.from_arrays([df["station"].astype(str), tt.dt.month, tt.dt.hour])
        out = self.table_.reindex(idx).to_numpy()
        fallback = df["station"].astype(str).map(self.station_).to_numpy(dtype=float)
        out = np.where(np.isnan(out), fallback, out)
        return np.where(np.isnan(out), self.global_, out)


class GBM:
    """Global LightGBM model across stations, one per horizon.

    Trained on log1p(PM2.5) to stabilise variance; early stopping on the
    validation split only. The test split is never seen during fitting/tuning.
    """

    def __init__(self, params: dict | None = None, use_station: bool = True):
        self.params = {
            "objective": "regression_l1", "learning_rate": 0.03, "num_leaves": 63,
            "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
            "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": CFG.seed,
            **(params or {}),
        }
        self.use_station = use_station

    def _X(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        return df[cols]

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, cols: list[str]) -> "GBM":
        import lightgbm as lgb
        self.cols_ = [c for c in cols if self.use_station or c != "station"]
        dtr = lgb.Dataset(self._X(train, self.cols_), np.log1p(train["y"]))
        dva = lgb.Dataset(self._X(val, self.cols_), np.log1p(val["y"]), reference=dtr)
        self.model_ = lgb.train(self.params, dtr, num_boost_round=5000, valid_sets=[dva],
                                callbacks=[lgb.early_stopping(200, verbose=False)])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(np.expm1(self.model_.predict(self._X(df, self.cols_),
                                                    num_iteration=self.model_.best_iteration)), 0, None)


def cams_raw(samples: pd.DataFrame, col: str = "cams_pm25_fc") -> np.ndarray:
    if col not in samples:
        raise KeyError(f"{col} not merged; run scripts/fetch_cams_forecast.py first")
    return samples[col].to_numpy()
