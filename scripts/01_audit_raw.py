"""Step 1: parse + clean raw CAMS-BD, write clean parquet, coverage and cleaning reports.

Usage: python scripts/01_audit_raw.py --raw data/raw/camsbd --out data/processed
Read the log and coverage table BEFORE fixing split dates in config.py.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aqibench import camsbd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(a.out / "cleaning.log", mode="w"),
                                                  logging.StreamHandler()])
raw, parse_stats = camsbd.load_raw_dir(a.raw)
parse_stats.to_csv(a.out / "parse_report.csv", index=False)
print(parse_stats.to_string())
clean, report = camsbd.clean(raw)
clean.to_parquet(a.out / "camsbd_hourly.parquet", index=False)
report.to_csv(a.out / "cleaning_report.csv", index=False)
cov = camsbd.coverage_table(clean)
cov.to_csv(a.out / "coverage_pm25_station_year.csv")
print(cov.to_string())
print(f"\nstations: {clean['station'].nunique()}  rows: {len(clean)}  "
      f"span: {clean['time'].min()} .. {clean['time'].max()}")
