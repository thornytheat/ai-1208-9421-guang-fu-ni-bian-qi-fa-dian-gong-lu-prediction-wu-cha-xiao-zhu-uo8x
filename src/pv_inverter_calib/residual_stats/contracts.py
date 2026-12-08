from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class StatsRegime(str, Enum):
    HEALTHY = "HEALTHY"
    INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES"
    DEGENERATE_ZERO_VARIANCE = "DEGENERATE_ZERO_VARIANCE"


@dataclass(frozen=True)
class AccumulatorSnapshot:
    count: int
    anchor_x: float
    anchor_y: float
    mean_dx: float
    mean_dy: float
    m2_x: float
    m2_y: float
    c_xy: float
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    @property
    def mean_x(self) -> float:
        return self.anchor_x + self.mean_dx if self.count > 0 else 0.0

    @property
    def mean_y(self) -> float:
        return self.anchor_y + self.mean_dy if self.count > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "anchor_x": self.anchor_x,
            "anchor_y": self.anchor_y,
            "mean_dx": self.mean_dx,
            "mean_dy": self.mean_dy,
            "mean_x": self.mean_x,
            "mean_y": self.mean_y,
            "m2_x": self.m2_x,
            "m2_y": self.m2_y,
            "c_xy": self.c_xy,
            "min_x": self.min_x,
            "max_x": self.max_x,
            "min_y": self.min_y,
            "max_y": self.max_y,
        }


@dataclass(frozen=True)
class ZScoreEvaluation:
    value: float
    mean: float
    std: float
    z_score: float
    regime: StatsRegime
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "mean": self.mean,
            "std": self.std,
            "z_score": self.z_score,
            "regime": self.regime.value,
            "is_valid": self.is_valid,
        }


@dataclass(frozen=True)
class ArrayStatsSummary:
    array_id: str
    valid_count: int
    night_zero_count: int
    trip_count: int
    missing_count: int
    residual_mean_kw: float
    residual_variance_kw2: float
    residual_std_kw: float
    irradiance_mean_wm2: float
    irradiance_std_wm2: float
    covariance_res_irrad: float
    correlation_res_irrad: float
    regime: StatsRegime
    snapshot: AccumulatorSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "array_id": self.array_id,
            "valid_count": self.valid_count,
            "night_zero_count": self.night_zero_count,
            "trip_count": self.trip_count,
            "missing_count": self.missing_count,
            "residual_mean_kw": self.residual_mean_kw,
            "residual_variance_kw2": self.residual_variance_kw2,
            "residual_std_kw": self.residual_std_kw,
            "irradiance_mean_wm2": self.irradiance_mean_wm2,
            "irradiance_std_wm2": self.irradiance_std_wm2,
            "covariance_res_irrad": self.covariance_res_irrad,
            "correlation_res_irrad": self.correlation_res_irrad,
            "regime": self.regime.value,
        }
