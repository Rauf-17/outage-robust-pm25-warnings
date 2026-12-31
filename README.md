# Outage-robust next-day PM2.5 health warnings (Bangladesh CAMS network)

Code, processed data and result tables for the paper
*"When the Monitor Goes Dark: Outage-Robust Next-Day PM2.5 Health Warnings from Bangladesh's National Monitoring Network"*.

The study forecasts next-day 24-h mean PM2.5 at 16 stations of Bangladesh's Continuous Air Monitoring Station (CAMS) network,
with a strictly chronological split (train 2013–2021, 2022 for early stopping and conformal calibration, test 2023–2024),
and measures how forecasts, Unhealthy-day warnings and prediction intervals degrade when a station's own monitor is offline.

## Data

* **CAMS-BD** (hourly air quality and meteorology, DoE Bangladesh), Mendeley Data, CC BY 4.0:
  https://data.mendeley.com/datasets/hwmzyh5w4w/1 (doi:10.17632/hwmzyh5w4w.1).
  `data/processed/camsbd_hourly.parquet` is our cleaned version of it, made by `scripts/01_audit_raw.py`
  (sentinel removal, physical-range checks, timestamp repairs; rows whose dates were rebuilt by position carry `ts_reconstructed`).
  It is redistributed under the same CC BY 4.0 licence; please cite the original dataset.
* **AQI-36** (Beijing, 36 stations), used for the replication. Not included here; download `pm25_ground.txt`
  from the PriSTI repository (https://github.com/LMZZML/PriSTI, `data/pm25/SampleData/pm25_ground.txt`) into `data/aqi36/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt torch matplotlib
python -m pytest tests -q                               # 5 passed
```

## Reproducing the paper

Run LightGBM jobs one at a time; neural models use one thread each (`torch.set_num_threads(1)`).

```bash
D=data/processed/camsbd_hourly.parquet
# (optional) rebuild the cleaned file from the raw Mendeley download
python scripts/01_audit_raw.py --raw data/raw/camsbd --out data/processed

# main benchmark: baselines, LightGBM variants, imputation baselines, conformal, leakage check, unseen stations
python scripts/07_daily_outage.py --data $D --out results/daily_v2
python scripts/07_daily_outage.py --data $D --out results/daily_v2_lag14 --max-lag 14 --quick
python scripts/07_daily_outage.py --data $D --out results/daily_v2_norecon --exclude-reconstructed --quick
python scripts/08_online_intervals.py --res results/daily_v2            # per-bin adaptive conformal

# neural models (3 seeds)
for m in gru gru_aug gru_aug_noid ggru_aug ggru_aug_noid; do
  python scripts/10_neural_baselines.py --data $D --daily results/daily_v2 --out results/neural_v2/$m --models $m
done

python scripts/11_aqi36_replication.py --ground data/aqi36/pm25_ground.txt --out results/aqi36_v2
python scripts/08_online_intervals.py --res results/aqi36_v2
python scripts/12_paired_tests.py --daily results/daily_v2 --neural results/neural_v2 --out results/daily_v2
python scripts/13_figures.py --data $D --daily results/daily_v2 --neural results/neural_v2 --lag14 results/daily_v2_lag14 --out figs
python scripts/14_best_window.py --data $D --station darussalam_dhaka --out results/best_window/darussalam_dhaka
```

`results/` holds the outputs behind every number in the paper (scenario skill with bootstrap CIs, per-category MAE,
POD/FAR/CSI, interval coverage, paired tests, leave-one-station-out, leakage check).

## Layout

```
aqibench/   parsing, cleaning, leakage-safe features and splits, baselines, models, conformal, metrics, AQI categories
scripts/    01 audit/clean, 07 benchmark, 08 adaptive intervals, 10 neural models, 11 AQI-36, 12 paired tests,
            13 figures, 14 "best 3 hours" exposure test
tests/      synthetic tests, including a check that future values never reach the inputs
results/    result tables and test-set predictions
```

AQI categories use the legacy (1999 US EPA) PM2.5 breakpoints with Bangladesh DoE category names (`aqibench/aqi.py`).
AQI is computed only from forecast or observed 24-h PM2.5, never used as a model input.

## Licence

Code: MIT (see `LICENSE`). Processed CAMS-BD data: CC BY 4.0, following the source dataset.
