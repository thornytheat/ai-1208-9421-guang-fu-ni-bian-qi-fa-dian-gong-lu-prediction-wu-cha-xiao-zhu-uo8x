from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class TelemetryState(str, Enum):
    VALID = "VALID"
    NIGHT_ZERO = "NIGHT_ZERO"
    INVERTER_TRIP = "INVERTER_TRIP"
    MISSING = "MISSING"


class StreamErrorCode(str, Enum):
    INVALID_UNIT = "INVALID_UNIT"
    OUT_OF_WATERMARK = "OUT_OF_WATERMARK"
    DUPLICATE_EVENT = "DUPLICATE_EVENT"
    BUFFER_OVERFLOW = "BUFFER_OVERFLOW"
    INVALID_PAYLOAD = "INVALID_PAYLOAD"


class IrradianceUnit(str, Enum):
    WM2 = "W/m^2"
    KWM2 = "kW/m^2"


class PowerUnit(str, Enum):
    KW = "kW"
    MW = "MW"


@dataclass(frozen=True)
class StreamBufferConfig:
    max_watermark_lag_sec: int = 300
    max_buffer_entries: int = 2048
    night_irradiance_floor_wm2: float = 5.0
    dedup_window_size: int = 8192

    def __post_init__(self) -> None:
        if self.max_watermark_lag_sec < 0:
            raise ValueError("max_watermark_lag_sec must be non-negative")
        if self.max_buffer_entries < 1:
            raise ValueError("max_buffer_entries must be at least 1")
        if self.night_irradiance_floor_wm2 < 0.0:
            raise ValueError("night_irradiance_floor_wm2 must be non-negative")
        if self.dedup_window_size < 1:
            raise ValueError("dedup_window_size must be at least 1")


@dataclass(frozen=True)
class RawTelemetry:
    event_id: str
    array_id: str
    string_id: str
    timestamp_sec: int
    solar_elevation_deg: float | None
    irradiance: float | None
    irradiance_unit: str
    forecast_power: float | None
    actual_power: float | None
    power_unit: str
    inverter_status: str = "ONLINE"
    grid_freq_hz: float = 50.0
    rated_capacity_kw: float = 2500.0

    @classmethod
    def from_mapping(cls, payload: dict[str, Any], default_array_id: str = "") -> "RawTelemetry":
        event_id = str(payload.get("event_id", "")).strip()
        array_id = str(payload.get("array_id", default_array_id)).strip()
        string_id = str(payload.get("string_id", f"{array_id}-S01")).strip()
        ts_raw = payload.get("timestamp_sec")
        if ts_raw is None:
            raise ValueError("timestamp_sec is required")
        timestamp_sec = int(ts_raw)
        return cls(
            event_id=event_id,
            array_id=array_id,
            string_id=string_id,
            timestamp_sec=timestamp_sec,
            solar_elevation_deg=_opt_float(payload.get("solar_elevation_deg")),
            irradiance=_opt_float(payload.get("irradiance")),
            irradiance_unit=str(payload.get("irradiance_unit", "W/m^2")),
            forecast_power=_opt_float(payload.get("forecast_power")),
            actual_power=_opt_float(payload.get("actual_power")),
            power_unit=str(payload.get("power_unit", "kW")),
            inverter_status=str(payload.get("inverter_status", "ONLINE")).upper(),
            grid_freq_hz=float(payload.get("grid_freq_hz", 50.0)),
            rated_capacity_kw=float(payload.get("rated_capacity_kw", 2500.0)),
        )


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


@dataclass(frozen=True)
class HarmonizedReading:
    event_id: str
    array_id: str
    string_id: str
    timestamp_sec: int
    solar_elevation_deg: float
    irradiance_wm2: float
    forecast_kw: float
    actual_kw: float
    residual_kw: float
    state: TelemetryState
    inverter_status: str
    grid_freq_hz: float
    rated_capacity_kw: float
    late_arrival_sec: int
    source_irradiance_unit: str
    source_power_unit: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "array_id": self.array_id,
            "string_id": self.string_id,
            "timestamp_sec": self.timestamp_sec,
            "solar_elevation_deg": self.solar_elevation_deg,
            "irradiance_wm2": self.irradiance_wm2,
            "forecast_kw": self.forecast_kw,
            "actual_kw": self.actual_kw,
            "residual_kw": self.residual_kw,
            "state": self.state.value,
            "inverter_status": self.inverter_status,
            "grid_freq_hz": self.grid_freq_hz,
            "rated_capacity_kw": self.rated_capacity_kw,
            "late_arrival_sec": self.late_arrival_sec,
            "source_irradiance_unit": self.source_irradiance_unit,
            "source_power_unit": self.source_power_unit,
        }


@dataclass(frozen=True)
class QuarantineRecord:
    event_id: str
    array_id: str
    timestamp_sec: int
    error_code: StreamErrorCode
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "array_id": self.array_id,
            "timestamp_sec": self.timestamp_sec,
            "error_code": self.error_code.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class IntakeResult:
    accepted: tuple[HarmonizedReading, ...]
    quarantined: tuple[QuarantineRecord, ...]
    watermark_sec: int
    buffered_count: int
    evicted_count: int
