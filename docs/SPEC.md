# Interface and Data Contract Specification

## 1. Canonical Units and Telemetry Schema

All external telemetry is converted immediately upon ingestion in `irrad_stream`:

| Field | Accepted Input Units | Canonical Internal Unit | Notes |
| --- | --- | --- | --- |
| `irradiance` | `W/m^2`, `kW/m^2` | `W/m^2` | `kW/m^2` values are converted at `1 kW/m^2 = 1000 W/m^2`. |
| `forecast_power` | `kW`, `MW` | `kW` | `MW` values are converted at `1 MW = 1000 kW`. |
| `actual_power` | `kW`, `MW` | `kW` | `MW` values are converted at `1 MW = 1000 kW`. |
| `solar_elevation_deg` | degrees | degrees | Range `[-90.0, 90.0]`. |
| `grid_freq_hz` | Hz | Hz | Nominal `50.0 Hz` or `60.0 Hz` per profile. |

### 1.1 Operational Telemetry States

Each harmonized record is tagged with a `TelemetryState`:

- `VALID`: Daytime generating sample with finite irradiance and power readings and online inverter status.
- `NIGHT_ZERO`: Solar elevation at or below horizon or irradiance below the configured nighttime floor with standby inverter status.
- `INVERTER_TRIP`: Inverter status reports `TRIPPED`, `FAULT`, or `OFFLINE`, or daytime irradiance is present with tripped breaker state.
- `MISSING`: Missing or non-finite numeric fields (`None`, `NaN`, `Inf`) or invalid sensor payload.

Only `VALID` observations update active forecast-residual accumulators, causal string bias estimates, and daylight drift histograms.

## 2. Typed Domain Error Codes

| Code | Subsystem | Trigger Condition |
| --- | --- | --- |
| `INVALID_UNIT` | `irrad_stream` | Unsupported irradiance or power unit label. |
| `OUT_OF_WATERMARK` | `irrad_stream` | Late telemetry arrives behind the active watermark beyond `max_watermark_lag_sec`. |
| `DUPLICATE_EVENT` | `irrad_stream` | Repeated `event_id` already committed within the deduplication window. |
| `BUFFER_OVERFLOW` | `irrad_stream` | Bounded intake buffer exceeds capacity; oldest expired entries are evicted deterministically. |
| `NON_CAUSAL_TIMESTAMP` | `bias_smoother` | Attempt to insert a timestamp earlier than the last finalized causal step for the same string. |
| `STALE_CALIBRATION_VERSION` | `curtail_arbiter` | Interval or drift snapshot version does not match the active plant calibration profile. |
| `VERSION_CONFLICT` | `solar_ledger` | Optimistic lock mismatch (`expected_version != current_version`) during profile update. |
| `UNKNOWN_VERSION` | `solar_ledger` | Rollback requested against a non-existent calibration version. |

## 3. Curtailment Actions

`curtail_arbiter` outputs one of four discrete `CurtailAction` values:

1. `DISPATCH_NOMINAL`: Exceedance probability below ramp cutoff, frequency within deadband, and no critical drift/OOD trigger.
2. `RESERVE_BUFFER`: Moderate forecast uncertainty, active drift alert, or isolated cloud-edge transient while grid frequency remains within tolerance.
3. `RAMP_CURTAIL`: Exceedance probability at or above `ramp_curtail_prob_cutoff`, or over-frequency beyond deadband combined with elevated residual risk.
4. `EMERGENCY_CLIP`: Exceedance probability at or above `emergency_clip_prob_cutoff` under high frequency excursion, or sustained critical over-frequency hazard.

## 4. HTTP API Contract

### `GET /healthz`
Returns `200 OK`:
```json
{
  "status": "ok",
  "plant_id": "SOLAR-WEST-04",
  "active_calibration_version": 1
}
```

### `GET /routes`
Returns `200 OK` listing all registered HTTP methods and URI templates.

### `POST /api/v1/arrays/<id>/telemetry`
Accepts either a single telemetry JSON object or `{"records": [...]}`. Returns ingestion counts, quarantined event codes, active calibration version, calibrated interval summary, and curtailment decision.

### `GET /api/v1/arrays/<id>/intervals`
Returns the latest calibrated forecast-error interval, exceedance probability, OOD cloud-edge flag, and `calibration_version` for `<id>`.

### `GET /api/v1/arrays/<id>/drift`
Returns the current daylight irradiance and residual drift scores, active daylight sample count, alert flag, and `calibration_version` for `<id>`.

### `POST /api/v1/calibrations`
Supports two operations:
- Publish a new version with `expected_version` and updated thresholds (`action: "publish"`).
- Roll back to an earlier version (`action: "rollback"`, `target_version`, `expected_version`).

Returns `200 OK` with the new active version and invalidated command count, or `409 Conflict` on optimistic version mismatch.

## 5. CLI Subcommands

- `python3 -m pv_inverter_calib.cli demo`: Executes a multi-array plant workflow including unit conversion, night standby filtering, cloud-edge spike protection, calibration update, and rollback invalidation; prints JSON to stdout.
- `python3 -m pv_inverter_calib.cli bench --items 1500`: Runs a synthetic high-volume telemetry stream, reporting elapsed time, throughput (records/sec), P95 per-record latency (ms), and peak traced heap usage (bytes).
- `python3 -m pv_inverter_calib.cli fuzz --seed 42`: Exercises extreme irradiance spikes, nighttime zero-variance sequences, affine unit scaling consistency, and order/chunk-merge consistency, reporting structured verification summaries.
- `python3 -m pv_inverter_calib.cli serve --host 0.0.0.0 --port 8000`: Starts the HTTP API server.
