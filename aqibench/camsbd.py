"""Parser for the raw CAMS-BD Excel export (Mendeley doi:10.17632/hwmzyh5w4w.1).

The dataset page documents: embedded header and unit rows, inconsistent station
names and unit labels, varying column order, partial years, downtime gaps, and
a solar-radiation / pressure column swap for Savar in the 2012-2021 file.

Structure found in the files (checked 2026-12-20, zip sha256 d9bec4d0...):
* one sheet per workbook, header in row 1, a 'Location' column for the station;
* 2022-2024: a single 'Date & Time' column; 2012-2021: 'Date' (Excel serial with or
  without a time fraction, or a dd/mm/yyyy string) plus 'Time' ('HH:MM', '24:00',
  or '12/31/1899 10:00:00 PM');
* one embedded unit row per station block; repeated header rows;
* ~8,000 rows in 2012-2021 (mostly Narayanganj) shifted one column right, repaired
  and verified with NOx = NO + NO2;
* column order differs between files (PM2.5/PM10 swap places), handled by header names;
* station names vary across files (STATION_ALIASES).
Every parsing and cleaning action is counted for the paper's data section.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG

log = logging.getLogger("camsbd")

# Canonical variable name -> regex on the lower-cased, stripped header cell.
# Order matters: the first matching pattern wins, and each variable is used once.
COLUMN_PATTERNS: dict[str, str] = {
    "station": r"^location$",
    "datetime": r"^date\s*&\s*time$",
    "date": r"^date$",
    "clock": r"^time$",
    "pm25": r"pm\s*2[\._]?5",
    "pm10": r"pm\s*10",
    "so2": r"^so\s*2$",
    "nox": r"^nox$",
    "no2": r"^no\s*2$",
    "no": r"^no$",
    "co": r"^co$",
    "o3": r"^o\s*3$",
    "vws": r"^vws$|v\s*wind",
    "ws": r"^ws$|^wind\s*speed$",
    "wd": r"^wd$|^wind\s*dir",
    "temp": r"^temp",
    "rh": r"^rh$|humid",
    "solar": r"^sr$|solar",
    "pressure": r"^bp$|pressure|baro",
    "rain": r"^rain",
}
VALUE_VARS = VALUE_ORDER = ["so2", "no", "no2", "nox", "co", "o3", "pm25", "pm10", "ws", "wd",
              "temp", "rh", "solar", "pressure", "rain", "vws"]

# Raw spelling (lower-cased, stripped) -> canonical station id.
# Assumptions to confirm with DoE metadata: "Agrabad Chittagong" is the CDA station at Agrabad,
# and the Chattogram TV-station site appears under four spellings.
STATION_ALIASES: dict[str, str] = {
    "agrabad chittagong": "cda_agrabad", "cda": "cda_agrabad",
    "tv st-chittagong": "tv_station_ctg", "tv center": "tv_station_ctg", "tv sation": "tv_station_ctg",
    "narayonganj": "narayanganj", "narayangonj": "narayanganj", "narayanganj": "narayanganj",
    "mymensing": "mymensingh", "mymensingh": "mymensingh",
    "sangsad": "sangsad_dhaka", "doe": "doe_agargaon_dhaka", "darussalam": "darussalam_dhaka",
    "barc": "barc_dhaka",
}


def canonical_station(raw: str) -> str:
    key = re.sub(r"\s+", " ", str(raw)).strip().lower()
    return STATION_ALIASES.get(key, re.sub(r"[^a-z0-9]+", "_", key).strip("_"))


def read_workbook(path: Path) -> pd.DataFrame:
    """Stream the first sheet into a frame of raw strings (header = first row)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    it = wb.worksheets[0].iter_rows(values_only=True)
    hdr = [str(h).strip() if h is not None else f"col{i}" for i, h in enumerate(next(it))]
    df = pd.DataFrame(list(it), columns=hdr)
    wb.close()
    return df


def _map_columns(header: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for h in header:
        hl = str(h).strip().lower()
        for var, pat in COLUMN_PATTERNS.items():
            if var not in mapping.values() and re.search(pat, hl):
                mapping[h] = var
                break
    return mapping


def _excel_serial(x: pd.Series) -> pd.Series:
    return pd.Timestamp("1899-12-30") + pd.to_timedelta(x, unit="D")


def _parse_clock(t: pd.Series) -> pd.Series:
    """'HH:MM[:SS]', '24:00', '12/31/1899 10:00:00 PM' -> Timedelta; anything else NaT."""
    t = t.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=t.index, dtype="timedelta64[ns]")
    hm = t.str.extract(r"^(\d{1,2}):(\d{2})(?::\d{2})?$")
    ok = hm[0].notna()
    out[ok] = pd.to_timedelta(hm.loc[ok, 0].astype(int), unit="h") + pd.to_timedelta(hm.loc[ok, 1].astype(int), unit="m")
    ampm = t.str.extract(r"(\d{1,2}):(\d{2}):\d{2}\s*([AP]M)$")
    ok2 = ampm[0].notna() & ~ok
    hr = ampm.loc[ok2, 0].astype(int)
    h = np.where(hr == 24, 24, hr % 12 + np.where(ampm.loc[ok2, 2] == "PM", 12, 0))
    out[ok2] = pd.to_timedelta(h, unit="h") + pd.to_timedelta(ampm.loc[ok2, 1].astype(int), unit="m")
    return out


def realign_shifted_rows(df: pd.DataFrame, value_cols: list[str], source: str) -> pd.DataFrame:
    """Repair rows whose values sit one column to the right of their header.

    Seen in the 2012-2021 file: rows with a full timestamp in 'Date' carry the SO2
    value in 'Time' and every later value one column late. The fix is confirmed
    per row by the identity NOx = NO + NO2 (within 10%) after shifting.
    """
    if "clock" not in df:
        return df
    clock_num = pd.to_numeric(df["clock"], errors="coerce")
    cand = clock_num.notna()
    if not cand.any():
        return df
    order = ["clock"] + value_cols
    block = df.loc[cand, order].apply(pd.to_numeric, errors="coerce").to_numpy()
    shifted = pd.DataFrame(block[:, :-1], columns=value_cols, index=df.index[cand])
    no, no2, nox = shifted["no"], shifted["no2"], shifted["nox"]
    check = (nox - (no + no2)).abs() <= 0.1 * nox.abs().clip(lower=1)
    nox_missing = nox.isna() | no.isna() | no2.isna()
    # Fallback when NOx is missing: shifted temperature and humidity must be physically plausible.
    plaus = pd.Series(True, index=shifted.index)
    if "temp" in shifted:
        plaus &= shifted["temp"].between(5, 45) | shifted["temp"].isna()
    if "rh" in shifted:
        plaus &= shifted["rh"].between(5, 100) | shifted["rh"].isna()
    confirmed = check | (nox_missing & plaus)
    idx = shifted.index[confirmed]
    df.loc[idx, value_cols] = shifted.loc[idx, value_cols]
    df.loc[idx, "clock"] = np.nan
    bad = shifted.index[~confirmed]
    df.loc[bad, value_cols] = np.nan  # misaligned but unverifiable: discard values, keep the timestamp
    df.loc[bad, "clock"] = np.nan
    log.warning("%s: realigned %d right-shifted rows (%d by NOx = NO + NO2, %d by T/RH plausibility); "
                "%d unverifiable rows set missing", source, len(idx), int(check.sum()),
                int((confirmed & ~check).sum()), len(bad))
    return df


def reconstruct_positional_timestamps(df: pd.DataFrame, t: pd.Series, source: str,
                                      min_clock_match: float = 0.99) -> tuple[pd.Series, pd.Series]:
    """Recover timestamps for station blocks that carry only a clock column.

    In the 2012-2021 file several station blocks (e.g. Khulna, Rangpur, Narsingdi)
    have an empty 'Date' column. Each such block has exactly the same number of
    rows as a dated block exported from the same template, and its clock strings
    match that block row by row. When both hold (clock agreement >= 99%), the dated
    block's timestamps are copied by position and the rows are flagged, so
    results can be reported with and without them. Blocks with no exact template
    match (e.g. Rajshahi, Sangsad) are left undated and dropped.
    """
    recon = pd.Series(False, index=df.index)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    blocks = {st: idx for st, idx in df.groupby("station", sort=False).groups.items()}
    dated = {st: idx for st, idx in blocks.items() if t[idx].notna().mean() > 0.9}
    for st, idx in blocks.items():
        if st in dated or t[idx].notna().mean() > 0.1:
            continue
        found = None
        for ref, ridx in dated.items():
            if len(ridx) != len(idx):
                continue
            a = _parse_clock(df.loc[idx, "clock"]).to_numpy()
            b = _parse_clock(df.loc[ridx, "clock"]).to_numpy()
            both = pd.notna(a) & pd.notna(b)
            if both.sum() >= 0.3 * len(idx) and (a[both] == b[both]).mean() >= min_clock_match:
                found = ref
                break
        if found is None:
            log.warning("%s: station block %r (%d rows) has no dates and no matching template; dropped",
                        source, st, len(idx))
            continue
        rt = t[dated[found]].to_numpy()
        t.loc[idx] = rt
        recon.loc[idx] = pd.notna(rt)
        log.warning("%s: reconstructed %d timestamps for %r from template block %r",
                    source, int(recon[idx].sum()), st, found)
    return t, recon


def standardize(raw: pd.DataFrame, source: str) -> tuple[pd.DataFrame, dict]:
    """Raw workbook frame -> tidy frame (station, time, variables) + counts for the report."""
    mapping = _map_columns(list(raw.columns))
    unmatched = [c for c in raw.columns if c not in mapping]
    if unmatched:
        log.info("%s: unmatched columns ignored: %s", source, unmatched)
    df = raw[list(mapping)].rename(columns=mapping).astype(object)
    stats = {"source": source, "rows_in": len(df)}
    value_cols = [v for v in VALUE_VARS if v in df]

    if "clock" in df:
        df = realign_shifted_rows(df, value_cols, source)

    if "datetime" in df:
        t = pd.to_datetime(df["datetime"], errors="coerce")
    else:
        d = df["date"]
        dnum = pd.to_numeric(d, errors="coerce")
        base = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        base[dnum.notna()] = _excel_serial(dnum[dnum.notna()])
        sd = dnum.isna() & d.notna()
        base[sd] = pd.to_datetime(d[sd].astype(str), errors="coerce", dayfirst=True)
        has_clock_in_date = dnum.notna() & ((dnum % 1).abs() > 1e-6)
        clock = _parse_clock(df["clock"]) if "clock" in df else pd.Series(pd.NaT, index=df.index)
        t = base.dt.round("min")
        need = ~has_clock_in_date
        t[need] = base[need].dt.normalize() + clock[need]
    df["ts_reconstructed"] = False
    if "clock" in df:
        t, recon = reconstruct_positional_timestamps(df, t, source)
        df["ts_reconstructed"] = recon
        stats["ts_reconstructed_rows"] = int(recon.sum())

    # Embedded unit rows and repeated header rows: unit-like or header-like strings in value columns.
    unit_like = df[value_cols].astype(str).apply(lambda c: c.str.contains(r"[a-zA-Z/%°]", regex=True)).sum(axis=1) >= 3
    df, t = df[~unit_like], t[~unit_like]
    stats["unit_or_header_rows"] = int(unit_like.sum())
    stats["unparseable_time"] = int(t.isna().sum())
    df = df.assign(time=t.dt.round("h")).dropna(subset=["time"])
    for v in value_cols:
        df[v] = pd.to_numeric(df[v], errors="coerce")
    df["station"] = df["station"].map(canonical_station)
    df["source_file"] = source
    keep = ["station", "time", "source_file", "ts_reconstructed"] + value_cols
    stats["rows_out"] = len(df)
    return df[keep], stats


def load_raw_dir(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every workbook under raw_dir. Returns (tidy frame, per-file parse stats)."""
    frames, stats = [], []
    for f in sorted(Path(raw_dir).glob("*.xls*")):
        df, st = standardize(read_workbook(f), f.name)
        frames.append(df)
        stats.append(st)
        log.info("%s: %s", f.name, st)
    if not frames:
        raise FileNotFoundError(f"no Excel workbooks under {raw_dir}")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(stats)


def fix_swapped_solar_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Swap solar/pressure per (station, file) when values are clearly exchanged.

    Data-driven rather than hard-coded: barometric pressure should sit near
    1000 hPa; solar radiation should not. Logged for the data section.
    """
    if not {"solar", "pressure"} <= set(df.columns):
        return df
    for (st, src), idx in df.groupby(["station", "source_file"]).groups.items():  # one block per station-file
        p_med, s_med = df.loc[idx, "pressure"].median(), df.loc[idx, "solar"].median()
        if 900 <= s_med <= 1100 and not (900 <= p_med <= 1100):
            df.loc[idx, ["solar", "pressure"]] = df.loc[idx, ["pressure", "solar"]].to_numpy()
            log.warning("swapped solar/pressure for %s in %s (medians %.1f / %.1f)", st, src, s_med, p_med)
    return df


def _flatline(s: pd.Series, min_run: int) -> pd.Series:
    run_id = (s != s.shift()).cumsum()
    run_len = s.groupby(run_id).transform("size")
    return (run_len >= min_run) & s.notna()


def clean(df: pd.DataFrame, cfg=CFG) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean hourly frame, cleaning report). Every rule is counted.

    Times are treated as local Bangladesh time (UTC+6, no DST) as exported; DoE
    hourly values are hour-ending averages (01:00 .. 24:00).
    """
    df = fix_swapped_solar_pressure(df.copy())
    report = []

    def note(rule, var, n, total):
        report.append({"rule": rule, "variable": var, "values_affected": int(n), "values_total": int(total)})

    # Duplicate station-hours (overlapping files or repeated blocks): keep the first non-null per variable.
    vars_ = [c for c in VALUE_ORDER if c in df] + (["ts_reconstructed"] if "ts_reconstructed" in df else [])
    n_before = len(df)
    df = df.sort_values(["station", "time", "source_file"])
    df = df.groupby(["station", "time"], as_index=False)[vars_].first()
    note("duplicate station-hours merged", "*", n_before - len(df), n_before)
    if df["time"].dt.tz is None:
        df["time"] = df["time"].dt.tz_localize(cfg.timezone)

    for v, (lo, hi) in cfg.valid_range.items():
        if v not in df:
            continue
        bad = (df[v] < lo) | (df[v] > hi)
        note("outside physical range", v, bad.sum(), df[v].notna().sum())
        df.loc[bad, v] = np.nan

    # Instrument full-scale sentinels: exactly 985 (BAM default range) or 1000 ug/m3.
    for v in ("pm25", "pm10"):
        if v in df:
            sent = df[v].isin([985.0, 1000.0])
            note("full-scale sentinel (985 or 1000)", v, sent.sum(), df[v].notna().sum())
            df.loc[sent, v] = np.nan

    df = df.sort_values(["station", "time"]).reset_index(drop=True)
    # Stuck sensors: identical consecutive values. Zero rain and night-time zero solar are legitimate.
    flat_rules = {"pm25": 6, "pm10": 6, "no2": 12, "o3": 12, "co": 12, "so2": 12,
                  "temp": 12, "rh": 12, "pressure": 12, "ws": 12, "wd": 12, "rain": 12, "solar": 12}
    for v, k in flat_rules.items():
        if v not in df:
            continue
        stuck = df.groupby("station", group_keys=False)[v].apply(lambda s: _flatline(s, k))
        if v in ("rain", "solar"):
            stuck &= df[v] != 0
        note(f"flat-line >= {k} h", v, stuck.sum(), df[v].notna().sum())
        df.loc[stuck, v] = np.nan

    # PM2.5 cannot exceed PM10 at the same site; allow 20% for instrument differences.
    if {"pm25", "pm10"} <= set(df.columns):
        bad = df["pm25"] > 1.2 * df["pm10"]
        note("PM2.5 > 1.2 x PM10", "pm25", bad.sum(), df["pm25"].notna().sum())
        df.loc[bad, "pm25"] = np.nan

    # Neighbour consistency for meteorology: a station-month whose daily mean differs from the
    # network median by more than the tolerance on over half its days is dropped for that variable.
    tol = {"temp": 5.0, "rh": 25.0, "pressure": 8.0}
    day = df["time"].dt.tz_convert(cfg.timezone).dt.floor("D")
    for v, tl in tol.items():
        if v not in df:
            continue
        dm = df.assign(day=day).groupby(["station", "day"])[v].mean().unstack("station")
        dev = (dm.sub(dm.median(axis=1), axis=0)).abs() > tl
        month = dev.index.tz_localize(None).to_period("M")
        frac = dev.groupby(month).mean()
        bad_months = frac.stack()
        bad_months = bad_months[bad_months > 0.5].index  # (month, station)
        mask = pd.Series(False, index=df.index)
        dmonth = day.dt.tz_localize(None).dt.to_period("M")
        for m, st in bad_months:
            mask |= (df["station"] == st) & (dmonth == m)
        mask &= df[v].notna()
        note("inconsistent with network (station-month)", v, mask.sum(), df[v].notna().sum())
        df.loc[mask, v] = np.nan
        if len(bad_months):
            log.warning("%s: dropped %d station-months: %s", v, len(bad_months),
                        sorted({(str(m), s) for m, s in bad_months})[:40])
    return df, pd.DataFrame(report)


def coverage_table(df: pd.DataFrame, var: str = "pm25") -> pd.DataFrame:
    """Fraction of hours with valid `var` per station and year."""
    d = df.assign(year=df["time"].dt.year)
    counts = d.groupby("year")["time"].size()
    d = d[d["year"].isin(counts[counts > 24 * 30].index)]  # drop stub years (e.g. the single 2025-01-01 00:00 hour)
    n_valid = d.groupby(["station", "year"])[var].count()
    hours = d.groupby("year")["time"].agg(lambda t: 8784 if pd.Timestamp(f"{t.iloc[0].year}-12-31").dayofyear == 366 else 8760)
    cov = (n_valid / n_valid.index.get_level_values("year").map(hours).to_numpy()).unstack("year")
    return cov.round(2)
