from __future__ import annotations

from collections import OrderedDict
import heapq
import math
from typing import Iterable

from .contracts import (
    HarmonizedReading,
    IntakeResult,
    IrradianceUnit,
    PowerUnit,
    QuarantineRecord,
    RawTelemetry,
    StreamBufferConfig,
    StreamErrorCode,
    TelemetryState,
)

_IRRADIANCE_FACTORS: dict[str, tuple[IrradianceUnit, float]] = {
    "w/m^2": (IrradianceUnit.WM2, 1.0),
    "w/m2": (IrradianceUnit.WM2, 1.0),
    "wm2": (IrradianceUnit.WM2, 1.0),
    "kw/m^2": (IrradianceUnit.KWM2, 1000.0),
    "kw/m2": (IrradianceUnit.KWM2, 1000.0),
    "kwm2": (IrradianceUnit.KWM2, 1000.0),
}

_POWER_FACTORS: dict[str, tuple[PowerUnit, float]] = {
    "kw": (PowerUnit.KW, 1.0),
    "mw": (PowerUnit.MW, 1000.0),
}

_TRIP_STATUSES = frozenset({"TRIPPED", "FAULT", "OFFLINE", "BREAKER_OPEN", "DC_TRIP", "AC_TRIP"})
_STANDBY_STATUSES = frozenset({"NIGHT_STANDBY", "STANDBY", "SLEEP"})


def convert_irradiance_wm2(value: float, unit: str) -> tuple[float, IrradianceUnit]:
    key = unit.strip().lower().replace(" ", "")
    spec = _IRRADIANCE_FACTORS.get(key)
    if spec is None:
        raise ValueError(f"Unsupported irradiance unit: {unit!r}")
    canonical_unit, scale = spec
    return float(value) * scale, canonical_unit


def convert_power_kw(value: float, unit: str) -> tuple[float, PowerUnit]:
    key = unit.strip().lower().replace(" ", "")
    spec = _POWER_FACTORS.get(key)
    if spec is None:
        raise ValueError(f"Unsupported power unit: {unit!r}")
    canonical_unit, scale = spec
    return float(value) * scale, canonical_unit


def _is_finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def classify_telemetry_state(
    inverter_status: str,
    solar_elevation_deg: float | None,
    irradiance_wm2: float | None,
    forecast_kw: float | None,
    actual_kw: float | None,
    night_floor_wm2: float,
) -> TelemetryState:
    status = inverter_status.strip().upper()
    if status in _TRIP_STATUSES:
        return TelemetryState.INVERTER_TRIP
    if not (
        _is_finite(solar_elevation_deg)
        and _is_finite(irradiance_wm2)
        and _is_finite(forecast_kw)
        and _is_finite(actual_kw)
    ):
        return TelemetryState.MISSING
    assert solar_elevation_deg is not None
    assert irradiance_wm2 is not None
    assert forecast_kw is not None
    assert actual_kw is not None
    if solar_elevation_deg < -90.0 or solar_elevation_deg > 90.0:
        return TelemetryState.MISSING
    if irradiance_wm2 < -1.0:
        return TelemetryState.MISSING
    if solar_elevation_deg <= 0.0:
        return TelemetryState.NIGHT_ZERO
    if status in _STANDBY_STATUSES and irradiance_wm2 < night_floor_wm2:
        return TelemetryState.NIGHT_ZERO
    if irradiance_wm2 < night_floor_wm2 and abs(actual_kw) <= 1e-6 and abs(forecast_kw) <= 1e-6:
        return TelemetryState.NIGHT_ZERO
    return TelemetryState.VALID


class _ArrayStreamBuffer:
    def __init__(self, max_entries: int) -> None:
        self.max_entries = max_entries
        self.max_seen_ts: int | None = None
        self.watermark_sec: int = 0
        self.heap: list[tuple[int, str, HarmonizedReading]] = []
        self.state_counts: dict[str, int] = {s.value: 0 for s in TelemetryState}
        self.quarantine_counts: dict[str, int] = {c.value: 0 for c in StreamErrorCode}


class IrradianceStreamIntake:
    def __init__(self, config: StreamBufferConfig | None = None) -> None:
        self.config = config or StreamBufferConfig()
        self._arrays: dict[str, _ArrayStreamBuffer] = {}
        self._seen_events: OrderedDict[str, int] = OrderedDict()

    def _get_array_state(self, array_id: str) -> _ArrayStreamBuffer:
        state = self._arrays.get(array_id)
        if state is None:
            state = _ArrayStreamBuffer(self.config.max_buffer_entries)
            self._arrays[array_id] = state
        return state

    def _record_event_id(self, event_id: str, timestamp_sec: int) -> bool:
        if event_id in self._seen_events:
            return False
        self._seen_events[event_id] = timestamp_sec
        while len(self._seen_events) > self.config.dedup_window_size:
            self._seen_events.popitem(last=False)
        return True

    def ingest(self, records: Iterable[RawTelemetry], flush_ready: bool = True) -> IntakeResult:
        accepted: list[HarmonizedReading] = []
        quarantined: list[QuarantineRecord] = []
        evicted_count = 0
        touched_arrays: set[str] = set()
        latest_watermark = 0

        for raw in records:
            if not raw.event_id or not raw.array_id:
                quarantined.append(
                    QuarantineRecord(
                        event_id=raw.event_id,
                        array_id=raw.array_id,
                        timestamp_sec=raw.timestamp_sec,
                        error_code=StreamErrorCode.INVALID_PAYLOAD,
                        detail="event_id and array_id must be non-empty",
                    )
                )
                continue

            arr_buf = self._get_array_state(raw.array_id)
            touched_arrays.add(raw.array_id)

            if not self._record_event_id(raw.event_id, raw.timestamp_sec):
                arr_buf.quarantine_counts[StreamErrorCode.DUPLICATE_EVENT.value] += 1
                quarantined.append(
                    QuarantineRecord(
                        event_id=raw.event_id,
                        array_id=raw.array_id,
                        timestamp_sec=raw.timestamp_sec,
                        error_code=StreamErrorCode.DUPLICATE_EVENT,
                        detail=f"Duplicate event_id {raw.event_id}",
                    )
                )
                continue

            if not math.isfinite(raw.grid_freq_hz) or raw.rated_capacity_kw <= 0.0:
                arr_buf.quarantine_counts[StreamErrorCode.INVALID_PAYLOAD.value] += 1
                quarantined.append(
                    QuarantineRecord(
                        event_id=raw.event_id,
                        array_id=raw.array_id,
                        timestamp_sec=raw.timestamp_sec,
                        error_code=StreamErrorCode.INVALID_PAYLOAD,
                        detail="grid_freq_hz must be finite and rated_capacity_kw positive",
                    )
                )
                continue

            try:
                irrad_wm2, canonical_irrad_unit = (
                    convert_irradiance_wm2(raw.irradiance, raw.irradiance_unit)
                    if raw.irradiance is not None
                    else (None, convert_irradiance_wm2(0.0, raw.irradiance_unit)[1])
                )
                forecast_kw, canonical_pwr_unit = (
                    convert_power_kw(raw.forecast_power, raw.power_unit)
                    if raw.forecast_power is not None
                    else (None, convert_power_kw(0.0, raw.power_unit)[1])
                )
                actual_kw, _ = (
                    convert_power_kw(raw.actual_power, raw.power_unit)
                    if raw.actual_power is not None
                    else (None, canonical_pwr_unit)
                )
            except ValueError as exc:
                arr_buf.quarantine_counts[StreamErrorCode.INVALID_UNIT.value] += 1
                quarantined.append(
                    QuarantineRecord(
                        event_id=raw.event_id,
                        array_id=raw.array_id,
                        timestamp_sec=raw.timestamp_sec,
                        error_code=StreamErrorCode.INVALID_UNIT,
                        detail=str(exc),
                    )
                )
                continue

            if arr_buf.max_seen_ts is not None and raw.timestamp_sec < arr_buf.watermark_sec:
                arr_buf.quarantine_counts[StreamErrorCode.OUT_OF_WATERMARK.value] += 1
                quarantined.append(
                    QuarantineRecord(
                        event_id=raw.event_id,
                        array_id=raw.array_id,
                        timestamp_sec=raw.timestamp_sec,
                        error_code=StreamErrorCode.OUT_OF_WATERMARK,
                        detail=(
                            f"Event timestamp {raw.timestamp_sec} trails watermark "
                            f"{arr_buf.watermark_sec}"
                        ),
                    )
                )
                continue

            late_sec = 0
            if arr_buf.max_seen_ts is None or raw.timestamp_sec > arr_buf.max_seen_ts:
                arr_buf.max_seen_ts = raw.timestamp_sec
                arr_buf.watermark_sec = max(0, arr_buf.max_seen_ts - self.config.max_watermark_lag_sec)
            else:
                late_sec = arr_buf.max_seen_ts - raw.timestamp_sec

            state = classify_telemetry_state(
                inverter_status=raw.inverter_status,
                solar_elevation_deg=raw.solar_elevation_deg,
                irradiance_wm2=irrad_wm2,
                forecast_kw=forecast_kw,
                actual_kw=actual_kw,
                night_floor_wm2=self.config.night_irradiance_floor_wm2,
            )

            safe_elev = float(raw.solar_elevation_deg) if _is_finite(raw.solar_elevation_deg) else 0.0
            safe_irrad = max(0.0, float(irrad_wm2)) if _is_finite(irrad_wm2) else 0.0
            safe_forecast = float(forecast_kw) if _is_finite(forecast_kw) else 0.0
            safe_actual = float(actual_kw) if _is_finite(actual_kw) else 0.0
            residual_kw = (
                safe_actual - safe_forecast if state is TelemetryState.VALID else 0.0
            )

            reading = HarmonizedReading(
                event_id=raw.event_id,
                array_id=raw.array_id,
                string_id=raw.string_id,
                timestamp_sec=raw.timestamp_sec,
                solar_elevation_deg=safe_elev,
                irradiance_wm2=safe_irrad,
                forecast_kw=safe_forecast,
                actual_kw=safe_actual,
                residual_kw=residual_kw,
                state=state,
                inverter_status=raw.inverter_status,
                grid_freq_hz=raw.grid_freq_hz,
                rated_capacity_kw=raw.rated_capacity_kw,
                late_arrival_sec=late_sec,
                source_irradiance_unit=canonical_irrad_unit.value,
                source_power_unit=canonical_pwr_unit.value,
            )
            arr_buf.state_counts[state.value] += 1
            heapq.heappush(arr_buf.heap, (reading.timestamp_sec, reading.event_id, reading))

            while len(arr_buf.heap) > arr_buf.max_entries:
                _, _, oldest = heapq.heappop(arr_buf.heap)
                evicted_count += 1
                arr_buf.quarantine_counts[StreamErrorCode.BUFFER_OVERFLOW.value] += 1
                quarantined.append(
                    QuarantineRecord(
                        event_id=oldest.event_id,
                        array_id=oldest.array_id,
                        timestamp_sec=oldest.timestamp_sec,
                        error_code=StreamErrorCode.BUFFER_OVERFLOW,
                        detail="Evicted oldest buffered entry due to bounded capacity",
                    )
                )

        if flush_ready:
            for array_id in sorted(touched_arrays):
                arr_buf = self._arrays[array_id]
                latest_watermark = max(latest_watermark, arr_buf.watermark_sec)
                while arr_buf.heap and arr_buf.heap[0][0] <= arr_buf.watermark_sec:
                    _, _, item = heapq.heappop(arr_buf.heap)
                    accepted.append(item)
        else:
            for array_id in touched_arrays:
                latest_watermark = max(latest_watermark, self._arrays[array_id].watermark_sec)

        total_buffered = sum(len(buf.heap) for buf in self._arrays.values())
        return IntakeResult(
            accepted=tuple(accepted),
            quarantined=tuple(quarantined),
            watermark_sec=latest_watermark,
            buffered_count=total_buffered,
            evicted_count=evicted_count,
        )

    def flush_array(self, array_id: str) -> tuple[HarmonizedReading, ...]:
        arr_buf = self._arrays.get(array_id)
        if arr_buf is None:
            return ()
        emitted: list[HarmonizedReading] = []
        while arr_buf.heap:
            _, _, item = heapq.heappop(arr_buf.heap)
            emitted.append(item)
        return tuple(emitted)

    def flush_all(self) -> tuple[HarmonizedReading, ...]:
        emitted: list[HarmonizedReading] = []
        for array_id in sorted(self._arrays):
            emitted.extend(self.flush_array(array_id))
        return tuple(emitted)

    def array_health(self, array_id: str) -> dict[str, object]:
        arr_buf = self._arrays.get(array_id)
        if arr_buf is None:
            return {
                "array_id": array_id,
                "watermark_sec": 0,
                "buffered_count": 0,
                "state_counts": {s.value: 0 for s in TelemetryState},
                "quarantine_counts": {c.value: 0 for c in StreamErrorCode},
            }
        return {
            "array_id": array_id,
            "watermark_sec": arr_buf.watermark_sec,
            "buffered_count": len(arr_buf.heap),
            "state_counts": dict(arr_buf.state_counts),
            "quarantine_counts": dict(arr_buf.quarantine_counts),
        }
