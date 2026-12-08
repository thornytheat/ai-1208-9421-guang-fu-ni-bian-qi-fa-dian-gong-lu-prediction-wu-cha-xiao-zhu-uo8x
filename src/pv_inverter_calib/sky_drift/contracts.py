from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class DriftStatus(str, Enum):
    INSUFFICIENT_DAYLIGHT = "INSUFFICIENT_DAYLIGHT"
    STABLE = "STABLE"
    WATCH = "WATCH"
    DRIFT_ALERT = "DRIFT_ALERT"


class BaselineSupport(str, Enum):
    """Whether the retained baseline still carries enough comparable daylight samples
    to back an alert after observations have been withdrawn."""

    NOT_APPLICABLE = "NOT_APPLICABLE"
    SUPPORTED = "SUPPORTED"
    INSUFFICIENT_COMPARABLE = "INSUFFICIENT_COMPARABLE"


@dataclass(frozen=True)
class DriftWindowConfig:
    baseline_size: int = 120
    active_size: int = 60
    min_daylight_samples: int = 12
    num_bins: int = 8
    dirichlet_alpha: float = 0.5
    # Minimum number of retained baseline samples whose irradiance regime is
    # comparable with the active window before an alert may be raised on sparse data.
    min_comparable_baseline: int = 12
    # Relative slack applied to the active irradiance span when building the
    # comparability band, so nearly-equal regimes remain comparable.
    irradiance_band_relative_margin: float = 0.1
    # Residual-evidence gates. Irradiance-only movement (e.g. the morning solar
    # ramp with unchanged forecast error) must never raise an alert by itself.
    # Thresholds sit above the finite-sample noise of an unchanged residual
    # window (JS ~= 0.09, PSI ~= 0.06) and below a genuine residual shift
    # (soiling: JS ~= 0.55, PSI ~= 3.5, variance doubling: JS ~= 0.25).
    residual_evidence_js: float = 0.12
    residual_evidence_psi: float = 0.20
    residual_evidence_median_shift_frac: float = 0.12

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
        if self.min_comparable_baseline < 1:
            raise ValueError("min_comparable_baseline must be >= 1")
        if not (0.0 <= self.irradiance_band_relative_margin <= 1.0):
            raise ValueError("irradiance_band_relative_margin must be in [0, 1]")
        if not (0.0 <= self.residual_evidence_js <= 1.0):
            raise ValueError("residual_evidence_js must be in [0, 1]")
        if self.residual_evidence_psi < 0.0:
            raise ValueError("residual_evidence_psi must be >= 0")
        if self.residual_evidence_median_shift_frac < 0.0:
            raise ValueError("residual_evidence_median_shift_frac must be >= 0")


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
    baseline_support: BaselineSupport = BaselineSupport.NOT_APPLICABLE
    comparable_baseline_count: int = 0
    irradiance_band_low_wm2: float = 0.0
    irradiance_band_high_wm2: float = 0.0
    retracted_daylight_count: int = 0
    has_residual_evidence: bool = True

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
            "baseline_support": self.baseline_support.value,
            "comparable_baseline_count": self.comparable_baseline_count,
            "irradiance_band_low_wm2": self.irradiance_band_low_wm2,
            "irradiance_band_high_wm2": self.irradiance_band_high_wm2,
            "retracted_daylight_count": self.retracted_daylight_count,
            "has_residual_evidence": self.has_residual_evidence,
        }


@dataclass(frozen=True)
class DriftRetractionResult:
    array_id: str
    requested_event_ids: tuple[str, ...]
    removed_daylight_event_ids: tuple[str, ...]
    removed_skipped_event_ids: tuple[str, ...]
    unknown_event_ids: tuple[str, ...]
    retained_daylight_count: int
    report: DriftReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "array_id": self.array_id,
            "requested_event_ids": list(self.requested_event_ids),
            "removed_daylight_event_ids": list(self.removed_daylight_event_ids),
            "removed_skipped_event_ids": list(self.removed_skipped_event_ids),
            "unknown_event_ids": list(self.unknown_event_ids),
            "retained_daylight_count": self.retained_daylight_count,
            "report": self.report.to_dict(),
        }
