# System Design: Solar Inverter Forecast Calibration Service

## 1. Operational Context

Centralized photovoltaic stations operate dozens of inverter arrays partitioned into electrical strings. Dispatch centers receive short-term power forecasts alongside live inverter SCADA readings and tilted-plane pyranometer measurements. Field operations introduce several recurring challenges:

1. **Mixed sensor units**: Legacy pyranometers emit `W/m^2` while newer weather skids report `kW/m^2`; string inverters report `kW` while substation meters report `MW`.
2. **Asynchronous meteorological arrivals**: Remote weather stations periodically reconnect and flush late records out of timestamp order, occasionally re-sending duplicate packets.
3. **Diurnal and fault regimes**: Nighttime standby produces zero output by design, which must be separated from missing SCADA payloads and daytime inverter trip alarms.
4. **Cloud-edge transients**: Broken cumulus decks produce sharp irradiance enhancement spikes that push inverter outputs and forecast residuals far outside nominal clear-sky bounds.
5. **Grid-code version governance**: Regional dispatch rules update curtailment thresholds and reserve margins; rollback events must invalidate stale curtailment commands so plant controllers never execute outdated limits.

## 2. Subsystem Architecture

The codebase is organized as eight isolated domain sub-packages under `src/pv_inverter_calib/` arranged in an acyclic dependency graph:

```
irrad_stream      solar_ledger
   |    |    \      /   |    \
   v    |     v    v    |     v
residual_stats  plant_normalizer  sky_drift
   |                 |   |          |
   |                 v   |          |
   |           bias_smoother        |
   |                 |   |          |
   +--------+--------+---+          |
            v                       |
      interval_calib                |
            |                       |
            +-----------+-----------+
                        v
                 curtail_arbiter
```

Each sub-package exposes a `contracts.py` module (immutable dataclasses, enumerations, and typed error codes) and a `service.py` module implementing stateful domain logic. Cross-package imports reference only public facades (`__init__`, `contracts`, `service`).

### 2.1 Telemetry Intake (`irrad_stream`)

Validates incoming payloads, normalizes irradiance to canonical `W/m^2` and power to canonical `kW`, classifies each record into `VALID`, `NIGHT_ZERO`, `INVERTER_TRIP`, or `MISSING`, deduplicates by `event_id`, and maintains a bounded per-array watermark buffer so late weather station arrivals within the lag window are reordered before downstream evaluation while excessively stale records are quarantined.

### 2.2 Streaming Residual Statistics (`residual_stats`)

Maintains per-array online statistics over forecast residuals (`actual_kw - forecast_kw`), irradiance, and cross-term covariance. Only `VALID` daytime observations enter active error accumulators; nighttime zero periods and tripped inverters are tracked separately in health counters so nighttime intervals never corrupt daytime error spread estimates. Accumulator snapshots can be merged across parallel array partitions or replayed in arbitrary batch chunking.

### 2.3 Array Normalization (`plant_normalizer`)

Transforms canonical array telemetry and residuals into normalized array-scoped operating coordinates using per-array rated capacity, solar elevation band, and the active plant calibration profile version. Array statistics remain strictly isolated so high-capacity subfields and low-capacity subfields do not distort each other's normalized scales.

### 2.4 Causal String Bias Smoother (`bias_smoother`)

Tracks per-string residual bias sequentially in causal timestamp order. Newly commissioned or recently serviced strings with sparse daytime history blend their local observations with the plant-level prior bias so early noise does not trigger false curtailment. Historical bias snapshots depend solely on observations up to their own timestamp.

### 2.5 Interval Calibration and Cloud-Edge Protection (`interval_calib`)

Combines array residual spread, normalized operating scale, string bias adjustment, and active calibration parameters to emit bounded lower/upper power error intervals and tail exceedance probabilities. When irradiance exceeds physical clear-sky ceilings or residuals fall far in the tail, the calibrator flags an out-of-distribution cloud-edge anomaly while keeping all numerical outputs finite and bounded.

### 2.6 Daylight Distribution Drift Monitor (`sky_drift`)

Maintains baseline and active sliding windows of daytime irradiance and normalized residuals. Nighttime standby samples and faulted records are excluded from histogram density bins, and bin counts apply smoothing so sparse daylight regimes or quiet weather spells produce stable drift indices without undefined ratios.

The monitor additionally supports auditable observation withdrawal and replay-safe alerting:

- **Bounded replay journal.** Each retained daylight observation is held in parallel primitive deques (`event_id`, irradiance, residual, tombstone flag) bounded to `baseline_size + active_size`, plus an O(1) live-event set. Per-array memory is therefore independent of stream length, and no per-sample object is allocated on the steady-state path.
- **Withdrawal by replay.** Withdrawing an `event_id` tombstones it and rebuilds the windows by replaying the surviving entries through the identical causal baseline-roll rule, so the post-withdrawal report matches a fresh replay over the same effective inputs. A reentrant lock makes concurrent `observe`/retract atomic; withdrawn evidence can never trigger a reserve mid-rebuild.
- **Residual-evidence gate.** Alerts require residual distribution movement (JS, PSI, or normalized median shift). Irradiance-only change such as the morning solar ramp with unchanged forecast error is held at `WATCH` and never changes dispatch, while persistent soiling under-generation still alerts.
- **Comparable-baseline gate.** A sparse retained baseline can only back an alert when enough of its samples lie in the active irradiance regime; an unrelated sparse baseline is flagged `INSUFFICIENT_COMPARABLE` and held at `WATCH`. A statistically sufficient baseline remains authoritative across a full regime change so under-generation is not missed.
- **Memoized evaluation.** Drift metrics are recomputed only when a window is marked dirty, so the baseline-roll check and the report within one observation share a single histogram evaluation, keeping the retraction-capable monitor within 2x of the legacy window-only P95 latency.

### 2.7 Grid Curtailment Arbiter (`curtail_arbiter`)

Evaluates calibrated exceedance risk, grid frequency deviation, active drift status, and cloud-edge anomaly flags against versioned dispatch cutoffs to select one of four actions:

- `DISPATCH_NOMINAL`: Standard grid injection.
- `RESERVE_BUFFER`: Hold spinning reserve margin without active inverter clipping.
- `RAMP_CURTAIL`: Apply controlled active-power ramp curtailment.
- `EMERGENCY_CLIP`: Immediate protective clipping for severe over-frequency or sustained tail exceedance.

Before issuing a command, the arbiter verifies that the interval snapshot and drift snapshot match the active plant calibration version.

### 2.8 Persistence and Calibration Governance (`solar_ledger`)

Uses SQLite in Write-Ahead Logging (`WAL`) mode under `APP_DATA_DIR` (or a caller-supplied path) to persist:

1. **Calibration versions**: Monotonic integer versions with optimistic lock checking (`expected_version`) and rollback support.
2. **Curtailment ledger**: Idempotent command persistence keyed by deterministic `command_key` so retries never duplicate dispatch actions.
3. **Version invalidation audit**: Publishing a new version or rolling back marks superseded curtailment entries from obsolete versions as `INVALIDATED` with an audit trail.

## 3. Cross-Module Version Propagation

Calibration version governance spans five subsystems:

1. `solar_ledger` stores and activates calibration profile `V`.
2. `plant_normalizer`, `interval_calib`, and `sky_drift` read `V` and stamp every normalized frame, calibrated interval, and drift report with `calibration_version = V`.
3. `curtail_arbiter` enforces version alignment across inputs and active profile `V`; mismatched inputs raise a typed `STALE_CALIBRATION_VERSION` error.
4. When grid dispatch rolls back from `V+1` to `V` (producing a new active revision `V+2` with `V`'s thresholds), `solar_ledger` atomically invalidates pending curtailment commands issued under `V+1`, and `engine.py` refreshes downstream modules to the newly active revision.
