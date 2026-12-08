from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CurtailAction(str, Enum):
    DISPATCH_NOMINAL = "DISPATCH_NOMINAL"
    RESERVE_BUFFER = "RESERVE_BUFFER"
    RAMP_CURTAIL = "RAMP_CURTAIL"
    EMERGENCY_CLIP = "EMERGENCY_CLIP"


class ArbiterErrorCode(str, Enum):
    STALE_CALIBRATION_VERSION = "STALE_CALIBRATION_VERSION"
    INVALID_DISPATCH_INPUT = "INVALID_DISPATCH_INPUT"


class StaleVersionError(RuntimeError):
    def __init__(
        self,
        expected_version: int,
        interval_version: int,
        drift_version: int,
    ) -> None:
        super().__init__(
            f"Stale calibration version: active=v{expected_version}, "
            f"interval=v{interval_version}, drift=v{drift_version}"
        )
        self.code = ArbiterErrorCode.STALE_CALIBRATION_VERSION
        self.expected_version = expected_version
        self.interval_version = interval_version
        self.drift_version = drift_version


@dataclass(frozen=True)
class DispatchPolicyConfig:
    ramp_curtail_max_fraction: float = 0.25
    emergency_clip_max_fraction: float = 0.60
    severe_over_freq_multiplier: float = 4.0
    transient_curtail_guard_enabled: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.ramp_curtail_max_fraction <= 1.0):
            raise ValueError("ramp_curtail_max_fraction must be in (0, 1]")
        if not (self.ramp_curtail_max_fraction <= self.emergency_clip_max_fraction <= 1.0):
            raise ValueError("emergency_clip_max_fraction must be >= ramp_curtail_max_fraction and <= 1")


@dataclass(frozen=True)
class CurtailmentDecision:
    command_key: str
    array_id: str
    timestamp_sec: int
    calibration_version: int
    action: CurtailAction
    curtail_kw: float
    target_export_kw: float
    exceedance_prob: float
    grid_freq_hz: float
    freq_deviation_hz: float
    drift_alert: bool
    ood_flag: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_key": self.command_key,
            "array_id": self.array_id,
            "timestamp_sec": self.timestamp_sec,
            "calibration_version": self.calibration_version,
            "action": self.action.value,
            "curtail_kw": self.curtail_kw,
            "target_export_kw": self.target_export_kw,
            "exceedance_prob": self.exceedance_prob,
            "grid_freq_hz": self.grid_freq_hz,
            "freq_deviation_hz": self.freq_deviation_hz,
            "drift_alert": self.drift_alert,
            "ood_flag": self.ood_flag,
            "reason_code": self.reason_code,
        }
