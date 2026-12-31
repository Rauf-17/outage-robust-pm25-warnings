"""Single place for experiment settings. Edit here, not in scripts."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    # Chronological split boundaries (inclusive start, exclusive end), local time.
    # Fixed 2026-12-20 from the coverage audit, before any model was trained:
    # 2013-2021 has 9 long-running stations; 5 more start in 2020; Rajshahi (2022) and
    # DoE Agargaon (2023) have no training data and act as unseen-station tests.
    train_start: str = "2013-01-01"
    train_end: str = "2022-01-01"
    val_start: str = "2022-01-01"
    val_end: str = "2023-01-01"
    test_start: str = "2023-01-01"
    test_end: str = "2025-01-01"

    timezone: str = "Asia/Dhaka"
    target: str = "pm25"
    horizons_h: tuple[int, ...] = (1, 6, 24, 48, 72)

    # Lags available at issue time t (hours back). Max lag also sets the gap buffer.
    lags_h: tuple[int, ...] = (0, 1, 2, 3, 6, 12, 24, 48, 72, 168)
    rolling_windows_h: tuple[int, ...] = (6, 24, 72, 168)

    pollutant_inputs: tuple[str, ...] = ("pm25", "pm10", "no2", "co", "o3", "so2")
    met_inputs: tuple[str, ...] = ("ws", "wd", "temp", "rh", "pressure", "rain", "solar")

    # Station is kept if target coverage >= this fraction in train AND test periods.
    min_coverage: float = 0.6

    # Physically plausible ranges for hourly values; outside -> NaN (logged).
    valid_range: dict = field(default_factory=lambda: {
        "pm25": (0.0, 1000.0), "pm10": (0.0, 2000.0), "no2": (0.0, 1000.0),
        "co": (0.0, 50.0), "o3": (0.0, 1000.0), "so2": (0.0, 1000.0),
        "ws": (0.0, 60.0), "wd": (0.0, 360.0), "temp": (-5.0, 50.0),
        "rh": (0.0, 100.0), "pressure": (900.0, 1100.0), "rain": (0.0, 300.0),
        "solar": (0.0, 1500.0),
    })

    conformal_alpha: float = 0.1  # 90% intervals
    seed: int = 42

    @property
    def gap_h(self) -> int:
        return max(max(self.lags_h), max(self.rolling_windows_h)) + max(self.horizons_h)


CFG = Config()
