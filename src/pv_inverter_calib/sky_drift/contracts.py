from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class DriftStatus(str, Enum):
    INSUFFICIENT_DAYLIGHT = "INSUFFICIENT_DAYLIGHT"
    STABLE = "STABLE"
    WATCH = "WATCH"
    DRIFT_ALERT = "DRIFT_ALERT"


@dataclass(frozen=True)
class DriftWindowConfig:
    baseline_size: int = 120
    active_size: int = 60
    min_daylight_samples: int = 12
    num_bins: int = 8
    dirichlet_alpha: float = 0.5

    def __post_init__(self) -> None:
        if self.baseline_size < 4:
            raise ValueError("baseline_size must be >= 4")
        if self.active_size < 4:
            raise ValueError("active_size must be >= 4")
        if self.min_daylight_samples < 2:
            raise ValueError("min_daylight_samples must be >= 2")
        if self.num_bins < 2:
            raise ValueError("num_bins must be >= 2")
        if self.dirichlet_alpha <= 0.0:
            raise ValueError("dirichlet_alpha must be > 0")


@dataclass(frozen=True)
class DriftReport:
    array_id: str
    calibration_version: int
    status: DriftStatus
    baseline_daylight_count: int
    active_daylight_count: int
    skipped_night_or_fault_count: int
    irradiance_js_norm: float
    irradiance_psi: float
    residual_js_norm: float
    residual_psi: float
    residual_median_shift_kw: float
    composite_drift_score: float
    alert_threshold: float
    is_alert: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "array_id": self.array_id,
            "calibration_version": self.calibration_version,
            "status": self.status.value,
            "baseline_daylight_count": self.baseline_daylight_count,
            "active_daylight_count": self.active_daylight_count,
            "skipped_night_or_fault_count": self.skipped_night_or_fault_count,
            "irradiance_js_norm": self.irradiance_js_norm,
            "irradiance_psi": self.irradiance_psi,
            "residual_js_norm": self.residual_js_norm,
            "residual_psi": self.residual_psi,
            "residual_median_shift_kw": self.residual_median_shift_kw,
            "composite_drift_score": self.composite_drift_score,
            "alert_threshold": self.alert_threshold,
            "is_alert": self.is_alert,
        }
