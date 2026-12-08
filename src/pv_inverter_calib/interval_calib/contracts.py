from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class OodAnomalyFlag(str, Enum):
    NORMAL = "NORMAL"
    CLOUD_EDGE_IRRADIANCE_SPIKE = "CLOUD_EDGE_IRRADIANCE_SPIKE"
    EXTREME_RESIDUAL_TAIL = "EXTREME_RESIDUAL_TAIL"
    DEGENERATE_NIGHT_OR_FLAT = "DEGENERATE_NIGHT_OR_FLAT"


@dataclass(frozen=True)
class IntervalCalibConfig:
    coverage_z: float = 1.96
    min_spread_capacity_ratio: float = 0.015
    cloud_edge_csi_cutoff: float = 1.35
    ood_z_cutoff: float = 4.5
    cloud_tail_scale_multiplier: float = 2.4
    cloud_tail_weight: float = 0.12

    def __post_init__(self) -> None:
        if self.coverage_z <= 0.0:
            raise ValueError("coverage_z must be positive")
        if self.min_spread_capacity_ratio <= 0.0:
            raise ValueError("min_spread_capacity_ratio must be positive")
        if not (0.0 < self.cloud_tail_weight < 1.0):
            raise ValueError("cloud_tail_weight must be in (0, 1)")


@dataclass(frozen=True)
class CalibratedInterval:
    array_id: str
    string_id: str
    timestamp_sec: int
    calibration_version: int
    forecast_kw: float
    bias_adjusted_center_kw: float
    effective_std_kw: float
    lower_bound_kw: float
    upper_bound_kw: float
    reserve_margin_kw: float
    exceedance_prob: float
    log_exceedance_prob: float
    standardized_z: float
    irradiance_wm2: float
    clear_sky_index: float
    ood_flag: OodAnomalyFlag
    is_ood: bool
    is_daylight_active: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "array_id": self.array_id,
            "string_id": self.string_id,
            "timestamp_sec": self.timestamp_sec,
            "calibration_version": self.calibration_version,
            "forecast_kw": self.forecast_kw,
            "bias_adjusted_center_kw": self.bias_adjusted_center_kw,
            "effective_std_kw": self.effective_std_kw,
            "lower_bound_kw": self.lower_bound_kw,
            "upper_bound_kw": self.upper_bound_kw,
            "reserve_margin_kw": self.reserve_margin_kw,
            "exceedance_prob": self.exceedance_prob,
            "log_exceedance_prob": self.log_exceedance_prob,
            "standardized_z": self.standardized_z,
            "irradiance_wm2": self.irradiance_wm2,
            "clear_sky_index": self.clear_sky_index,
            "ood_flag": self.ood_flag.value,
            "is_ood": self.is_ood,
            "is_daylight_active": self.is_daylight_active,
        }
