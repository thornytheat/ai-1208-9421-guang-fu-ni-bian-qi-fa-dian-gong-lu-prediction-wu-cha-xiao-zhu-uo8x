> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# pv_inverter_calib

Utility-scale photovoltaic inverter forecast-residual calibration, cloud-transient guardrail, and grid-dispatch curtailment service built strictly on the Python 3.11 standard library.

## Scope

Centralized solar plants combine multi-vendor pyranometers, inverter strings of varying capacities, and regional meteorological station telemetry. Incoming telemetry arrives with heterogeneous units (`W/m^2` and `kW/m^2` irradiance, `kW` and `MW` active power), delayed meteorological backfills, nighttime standby periods, inverter trip faults, and brief cloud-edge irradiance spikes.

`pv_inverter_calib` ingests these telemetry streams, computes calibrated forecast-error intervals and exceedance risk under active plant calibration versions, monitors sliding-window irradiance and residual distribution drift, and issues auditable curtailment decisions (`DISPATCH_NOMINAL`, `RESERVE_BUFFER`, `RAMP_CURTAIL`, `EMERGENCY_CLIP`) stored in a SQLite WAL ledger.

## Package Layout

- `src/pv_inverter_calib/irrad_stream`: Telemetry intake, unit harmonization, tri-state operational classification (`MISSING`, `NIGHT_ZERO`, `INVERTER_TRIP`), deduplication, and bounded out-of-order watermark buffering.
- `src/pv_inverter_calib/residual_stats`: Single-pass streaming residual accumulator supporting incremental ingestion and shard merging across arrays.
- `src/pv_inverter_calib/plant_normalizer`: Array-scoped and solar-elevation-aware normalization bound to active calibration versions.
- `src/pv_inverter_calib/bias_smoother`: Causal string-level bias tracking and low-sample stabilization for newly commissioned inverter strings.
- `src/pv_inverter_calib/interval_calib`: Prediction interval builder, exceedance risk estimator, and extreme cloud-edge irradiance anomaly flagging.
- `src/pv_inverter_calib/sky_drift`: Sliding-window irradiance and forecast-residual distribution shift detector with daylight gating, residual-evidence and comparable-baseline alert gates, and deterministic observation withdrawal via bounded replay journals.
- `src/pv_inverter_calib/curtail_arbiter`: Grid-dispatch curtailment decision arbiter balancing frequency stability and unnecessary curtailment against versioned cutoffs.
- `src/pv_inverter_calib/solar_ledger`: SQLite WAL storage for versioned plant calibration profiles, optimistic version updates, idempotent curtailment records, and rollback audit trails.
- `src/pv_inverter_calib/engine.py`: Plant pipeline coordinator wiring the eight domain packages.
- `src/pv_inverter_calib/cli.py`: Command-line interface (`demo`, `bench`, `fuzz`, `serve`).
- `src/pv_inverter_calib/server.py`: Standard-library HTTP API server (`ThreadingHTTPServer`).

## Quick Start

Run the unit test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

Run the CLI workflows:

```bash
PYTHONPATH=src python3 -m pv_inverter_calib.cli demo
PYTHONPATH=src python3 -m pv_inverter_calib.cli bench --items 1500
PYTHONPATH=src python3 -m pv_inverter_calib.cli fuzz --seed 42
PYTHONPATH=src python3 -m pv_inverter_calib.cli drift-replay --arrays 4 --per-array 10000
PYTHONPATH=src python3 -m pv_inverter_calib.cli serve --host 127.0.0.1 --port 8000
```

Run via Docker Compose:

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18320/healthz
curl -fsS http://127.0.0.1:18320/routes
```

## HTTP Endpoints

- `GET /healthz`: Liveness and active calibration version status.
- `GET /routes`: Machine-readable list of registered routes.
- `POST /api/v1/arrays/<id>/telemetry`: Ingest one or more inverter/pyranometer telemetry records and evaluate curtailment guidance.
- `GET /api/v1/arrays/<id>/intervals`: Retrieve current calibrated error interval, exceedance risk, and cloud-edge flag for an array.
- `GET /api/v1/arrays/<id>/drift`: Retrieve daylight sliding-window irradiance and residual drift report for an array.
- `POST /api/v1/arrays/<id>/drift/retractions`: Withdraw inaccurate observations by `event_id` and rebuild the drift windows by deterministic replay so the report matches a replay over the surviving valid inputs.
- `POST /api/v1/calibrations`: Publish a new versioned calibration profile or roll back to a previous version with optimistic concurrency checking.

## Documentation

- Architecture and version propagation: `docs/DESIGN.md`
- Data contracts, error codes, and operational invariants: `docs/SPEC.md`
