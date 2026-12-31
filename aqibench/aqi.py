"""PM2.5 -> AQI conversion and health categories.

Two schemes are supported:

* ``us_epa_2024``: US EPA AQI after the February 2024 PM2.5 revision
  (Good upper bound lowered to 9.0 ug/m3).
* ``legacy_1999``: the 1999 US EPA PM2.5 AQI (Federal Register 64(149):42530,
  4 Aug 1999, Table 3: 15 / 40 / 65 / 150 / 250 / 350 / 500 ug/m3), with
  Bangladesh DoE category names. This is the table used as the
  DoE / literature reference; its PM2.5 cut-offs are identical to
  the 1999 EPA values. Whether DoE officially uses it is NOT yet confirmed from a
  DoE document, so the paper calls it the "legacy (1999 EPA) breakpoints used in
  Bangladeshi reporting and literature" until a DoE source is found.

AQI is always computed from (forecast or observed) 24-h mean PM2.5, never used
as a model input, so the target definition cannot leak into features.
"""
from __future__ import annotations

import numpy as np

# (C_low, C_high, I_low, I_high, category)
US_EPA_2024 = [
    (0.0, 9.0, 0, 50, "Good"),
    (9.1, 35.4, 51, 100, "Moderate"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
    (55.5, 125.4, 151, 200, "Unhealthy"),
    (125.5, 225.4, 201, 300, "Very Unhealthy"),
    (225.5, 325.4, 301, 500, "Hazardous"),
]

LEGACY_1999 = [
    (0.0, 15.4, 0, 50, "Good"),
    (15.5, 40.4, 51, 100, "Moderate"),
    (40.5, 65.4, 101, 150, "Caution"),
    (65.5, 150.4, 151, 200, "Unhealthy"),
    (150.5, 250.4, 201, 300, "Very Unhealthy"),
    (250.5, 350.4, 301, 400, "Extremely Unhealthy"),
    (350.5, 500.4, 401, 500, "Extremely Unhealthy"),
]

SCHEMES = {"us_epa_2024": US_EPA_2024, "legacy_1999": LEGACY_1999}


def _table(scheme: str):
    try:
        return SCHEMES[scheme]
    except KeyError as e:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {list(SCHEMES)}") from e


def pm25_to_aqi(conc, scheme: str = "us_epa_2024") -> np.ndarray:
    """Piecewise-linear AQI from 24-h mean PM2.5 (ug/m3). NaN in, NaN out."""
    table = _table(scheme)
    c = np.asarray(conc, dtype=float)
    # EPA truncates to 0.1 ug/m3 before lookup.
    c = np.floor(c * 10.0) / 10.0
    out = np.full(c.shape, np.nan)
    for c_lo, c_hi, i_lo, i_hi, _ in table:
        m = (c >= c_lo) & (c <= c_hi)
        out[m] = (i_hi - i_lo) / (c_hi - c_lo) * (c[m] - c_lo) + i_lo
    top = table[-1]
    out[c > top[1]] = top[3]  # cap at scale maximum
    # Values falling in the 0.1 gaps after truncation cannot occur; negatives stay NaN.
    return np.round(out)


def category_names(scheme: str = "us_epa_2024") -> list[str]:
    names: list[str] = []
    for row in _table(scheme):
        if row[4] not in names:
            names.append(row[4])
    return names


def pm25_to_category(conc, scheme: str = "us_epa_2024") -> np.ndarray:
    """Integer category index (0 = best). NaN -> -1."""
    table = _table(scheme)
    names = category_names(scheme)
    c = np.floor(np.asarray(conc, dtype=float) * 10.0) / 10.0
    out = np.full(c.shape, -1, dtype=int)
    for c_lo, c_hi, _ilo, _ihi, name in table:
        out[(c >= c_lo) & (c <= c_hi)] = names.index(name)
    out[c > table[-1][1]] = len(names) - 1
    return out


def unhealthy_threshold(scheme: str = "us_epa_2024") -> int:
    """Index of the first category treated as an 'Unhealthy' warning event."""
    return category_names(scheme).index("Unhealthy")
