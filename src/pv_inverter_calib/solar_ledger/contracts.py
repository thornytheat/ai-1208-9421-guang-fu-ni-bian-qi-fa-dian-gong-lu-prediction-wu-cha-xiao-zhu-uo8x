from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class LedgerErrorCode(str, Enum):
    VERSION_CONFLICT = "VERSION_CONFLICT"
    UNKNOWN_VERSION = "UNKNOWN_VERSION"
    INVALID_PROFILE = "INVALID_PROFILE"


class LedgerError(RuntimeError):
    def __init__(self, code: LedgerErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class CommandStatus(str, Enum):
    ACTIVE = "ACTIVE"
    INVALIDATED = "INVALIDATED"
    SUPERSEDED = "SUPERSEDED"


@dataclass(frozen=True)
class CalibrationProfile:
    version: int
    plant_id: str
    nominal_capacity_kw: float
    nominal_irradiance_wm2: float
    max_physical_irradiance_wm2: float
    reserve_margin_kw: float
    ramp_curtail_prob_cutoff: float
    emergency_clip_prob_cutoff: float
    drift_alert_threshold: float
    nominal_freq_hz: float
    freq_deadband_hz: float
    prior_bias_kw: float
    shrinkage_pseudo_count: float
    ewma_alpha: float
    updated_by: str
    created_at_sec: int
    rolled_back_from: int | None = None

    def __post_init__(self) -> None:
        if self.version < 1:
            raise LedgerError(LedgerErrorCode.INVALID_PROFILE, "version must be >= 1")
        if self.nominal_capacity_kw <= 0.0:
            raise LedgerError(LedgerErrorCode.INVALID_PROFILE, "nominal_capacity_kw must be > 0")
        if self.nominal_irradiance_wm2 <= 0.0:
            raise LedgerError(LedgerErrorCode.INVALID_PROFILE, "nominal_irradiance_wm2 must be > 0")
        if self.max_physical_irradiance_wm2 <= self.nominal_irradiance_wm2 * 0.5:
            raise LedgerError(
                LedgerErrorCode.INVALID_PROFILE,
                "max_physical_irradiance_wm2 is unrealistically low",
            )
        if not (0.0 < self.ramp_curtail_prob_cutoff < self.emergency_clip_prob_cutoff <= 1.0):
            raise LedgerError(
                LedgerErrorCode.INVALID_PROFILE,
                "curtailment probability cutoffs must satisfy 0 < ramp < emergency <= 1",
            )
        if self.drift_alert_threshold <= 0.0:
            raise LedgerError(LedgerErrorCode.INVALID_PROFILE, "drift_alert_threshold must be > 0")
        if self.freq_deadband_hz <= 0.0:
            raise LedgerError(LedgerErrorCode.INVALID_PROFILE, "freq_deadband_hz must be > 0")
        if self.shrinkage_pseudo_count < 0.0:
            raise LedgerError(LedgerErrorCode.INVALID_PROFILE, "shrinkage_pseudo_count must be >= 0")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise LedgerError(LedgerErrorCode.INVALID_PROFILE, "ewma_alpha must be in (0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "plant_id": self.plant_id,
            "nominal_capacity_kw": self.nominal_capacity_kw,
            "nominal_irradiance_wm2": self.nominal_irradiance_wm2,
            "max_physical_irradiance_wm2": self.max_physical_irradiance_wm2,
            "reserve_margin_kw": self.reserve_margin_kw,
            "ramp_curtail_prob_cutoff": self.ramp_curtail_prob_cutoff,
            "emergency_clip_prob_cutoff": self.emergency_clip_prob_cutoff,
            "drift_alert_threshold": self.drift_alert_threshold,
            "nominal_freq_hz": self.nominal_freq_hz,
            "freq_deadband_hz": self.freq_deadband_hz,
            "prior_bias_kw": self.prior_bias_kw,
            "shrinkage_pseudo_count": self.shrinkage_pseudo_count,
            "ewma_alpha": self.ewma_alpha,
            "updated_by": self.updated_by,
            "created_at_sec": self.created_at_sec,
            "rolled_back_from": self.rolled_back_from,
        }


@dataclass(frozen=True)
class CurtailmentLedgerEntry:
    command_key: str
    array_id: str
    calibration_version: int
    action: str
    curtail_kw: float
    exceedance_prob: float
    grid_freq_hz: float
    reason_code: str
    status: CommandStatus
    created_at_sec: int
    invalidated_by_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_key": self.command_key,
            "array_id": self.array_id,
            "calibration_version": self.calibration_version,
            "action": self.action,
            "curtail_kw": self.curtail_kw,
            "exceedance_prob": self.exceedance_prob,
            "grid_freq_hz": self.grid_freq_hz,
            "reason_code": self.reason_code,
            "status": self.status.value,
            "created_at_sec": self.created_at_sec,
            "invalidated_by_version": self.invalidated_by_version,
        }


@dataclass(frozen=True)
class VersionTransitionResult:
    previous_version: int
    active_profile: CalibrationProfile
    invalidated_commands: int
    audit_id: int
    transition_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "active_profile": self.active_profile.to_dict(),
            "invalidated_commands": self.invalidated_commands,
            "audit_id": self.audit_id,
            "transition_type": self.transition_type,
        }


@dataclass(frozen=True)
class AuditRecord:
    audit_id: int
    transition_type: str
    from_version: int
    to_version: int
    actor: str
    reason: str
    invalidated_count: int
    created_at_sec: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "transition_type": self.transition_type,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "actor": self.actor,
            "reason": self.reason,
            "invalidated_count": self.invalidated_count,
            "created_at_sec": self.created_at_sec,
        }
