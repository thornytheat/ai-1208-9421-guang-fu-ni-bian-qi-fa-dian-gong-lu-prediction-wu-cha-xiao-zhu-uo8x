from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ElevationBand(str, Enum):
    NIGHT = "NIGHT"
    LOW_SUN = "LOW_SUN"
    MID_SUN = "MID_SUN"
    HIGH_SUN = "HIGH_SUN"


@dataclass(frozen=True)
class ArrayScaleParameters:
    array_id: str
    elevation_band: ElevationBand
    calibration_version: int
    sample_count: int
    residual_center_kw: float
    residual_scale_kw: float
    irradiance_center_wm2: float
    irradiance_scale_wm2: float
    rated_capacity_kw: float
    is_degenerate_scale: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "array_id": self.array_id,
            "elevation_band": self.elevation_band.value,
            "calibration_version": self.calibration_version,
            "sample_count": self.sample_count,
            "residual_center_kw": self.residual_center_kw,
            "residual_scale_kw": self.residual_scale_kw,
            "irradiance_center_wm2": self.irradiance_center_wm2,
            "irradiance_scale_wm2": self.irradiance_scale_wm2,
            "rated_capacity_kw": self.rated_capacity_kw,
            "is_degenerate_scale": self.is_degenerate_scale,
        }


@dataclass(frozen=True)
class NormalizedTelemetryFrame:
    event_id: str
    array_id: str
    string_id: str
    timestamp_sec: int
    calibration_version: int
    elevation_band: ElevationBand
    capacity_pu_residual: float
    standardized_residual: float
    clear_sky_index: float
    irradiance_zscore: float
    rated_capacity_kw: float
    raw_residual_kw: float
    raw_irradiance_wm2: float
    is_daylight_active: bool
    is_scale_degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "array_id": self.array_id,
            "string_id": self.string_id,
            "timestamp_sec": self.timestamp_sec,
            "calibration_version": self.calibration_version,
            "elevation_band": self.elevation_band.value,
            "capacity_pu_residual": self.capacity_pu_residual,
            "standardized_residual": self.standardized_residual,
            "clear_sky_index": self.clear_sky_index,
            "irradiance_zscore": self.irradiance_zscore,
            "rated_capacity_kw": self.rated_capacity_kw,
            "raw_residual_kw": self.raw_residual_kw,
            "raw_irradiance_wm2": self.raw_irradiance_wm2,
            "is_daylight_active": self.is_daylight_active,
            "is_scale_degenerate": self.is_scale_degenerate,
        }
