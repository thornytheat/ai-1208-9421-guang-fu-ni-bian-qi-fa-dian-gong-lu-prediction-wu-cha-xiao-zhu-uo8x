from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time
import tracemalloc
from typing import Any, Iterable

from .bias_smoother import BiasSmootherConfig, CausalBiasSmoother
from .curtail_arbiter import CurtailmentArbiter, CurtailmentDecision
from .interval_calib import CalibratedInterval, IntervalCalibrator
from .irrad_stream import (
    IrradianceStreamIntake,
    RawTelemetry,
    StreamBufferConfig,
    TelemetryState,
)
from .plant_normalizer import PlantNormalizer
from .residual_stats import BivariateOnlineAccumulator, ResidualStatsEngine
from .sky_drift import DriftReport, DriftWindowConfig, SkyDriftMonitor
from .solar_ledger import (
    CalibrationProfile,
    CommandStatus,
    SolarCalibrationLedger,
    VersionTransitionResult,
    default_calibration_profile,
)


def _default_data_dir() -> Path:
    env_dir = os.environ.get("APP_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "pv_inverter_calib_data"


def _load_profile_config(config_path: Path | None) -> tuple[CalibrationProfile, StreamBufferConfig, DriftWindowConfig]:
    profile = default_calibration_profile()
    stream_cfg = StreamBufferConfig()
    drift_cfg = DriftWindowConfig()
    if config_path is None or not config_path.is_file():
        return profile, stream_cfg, drift_cfg
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    plant_id = str(raw.get("plant_id", profile.plant_id))
    prof_raw = raw.get("default_profile", {})
    if prof_raw:
        profile = CalibrationProfile(
            version=int(prof_raw.get("version", 1)),
            plant_id=plant_id,
            nominal_capacity_kw=float(prof_raw.get("nominal_capacity_kw", 2500.0)),
            nominal_irradiance_wm2=float(prof_raw.get("nominal_irradiance_wm2", 1000.0)),
            max_physical_irradiance_wm2=float(prof_raw.get("max_physical_irradiance_wm2", 1450.0)),
            reserve_margin_kw=float(prof_raw.get("reserve_margin_kw", 120.0)),
            ramp_curtail_prob_cutoff=float(prof_raw.get("ramp_curtail_prob_cutoff", 0.12)),
            emergency_clip_prob_cutoff=float(prof_raw.get("emergency_clip_prob_cutoff", 0.30)),
            drift_alert_threshold=float(prof_raw.get("drift_alert_threshold", 0.18)),
            nominal_freq_hz=float(prof_raw.get("nominal_freq_hz", 50.0)),
            freq_deadband_hz=float(prof_raw.get("freq_deadband_hz", 0.05)),
            prior_bias_kw=float(prof_raw.get("prior_bias_kw", 0.0)),
            shrinkage_pseudo_count=float(prof_raw.get("shrinkage_pseudo_count", 12.0)),
            ewma_alpha=float(prof_raw.get("ewma_alpha", 0.25)),
            updated_by=str(prof_raw.get("updated_by", "grid_bootstrap")),
            created_at_sec=int(time.time()),
            rolled_back_from=None,
        )
    buf_raw = raw.get("stream_buffer", {})
    if buf_raw:
        stream_cfg = StreamBufferConfig(
            max_watermark_lag_sec=int(buf_raw.get("max_watermark_lag_sec", 300)),
            max_buffer_entries=int(buf_raw.get("max_buffer_entries", 2048)),
            night_irradiance_floor_wm2=float(buf_raw.get("night_irradiance_floor_wm2", 5.0)),
        )
    dr_raw = raw.get("drift_window", {})
    if dr_raw:
        drift_cfg = DriftWindowConfig(
            baseline_size=int(dr_raw.get("baseline_size", 120)),
            active_size=int(dr_raw.get("active_size", 60)),
            num_bins=int(dr_raw.get("num_bins", 8)),
            dirichlet_alpha=float(dr_raw.get("dirichlet_alpha", 0.5)),
        )
    return profile, stream_cfg, drift_cfg


class SolarCalibrationEngine:
    """End-to-end solar inverter calibration pipeline wiring all 8 domain modules."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.data_dir = Path(data_dir) if data_dir is not None else _default_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = Path(config_path) if config_path is not None else None
        initial_profile, stream_cfg, drift_cfg = _load_profile_config(cfg_file)

        self.ledger = SolarCalibrationLedger(
            db_path=self.data_dir / "solar_ledger.sqlite3",
            initial_profile=initial_profile,
        )
        active = self.ledger.get_active_profile()

        self.intake = IrradianceStreamIntake(stream_cfg)
        self.stats = ResidualStatsEngine()
        self.normalizer = PlantNormalizer(active)
        self.smoother = CausalBiasSmoother(
            BiasSmootherConfig(
                prior_bias_kw=active.prior_bias_kw,
                shrinkage_pseudo_count=active.shrinkage_pseudo_count,
                ewma_alpha=active.ewma_alpha,
            )
        )
        self.drift = SkyDriftMonitor(active, drift_cfg)
        self.calibrator = IntervalCalibrator(active)
        self.arbiter = CurtailmentArbiter(active)

    def close(self) -> None:
        with self._lock:
            self.ledger.close()

    def _propagate_profile(self, profile: CalibrationProfile) -> None:
        self.normalizer.sync_profile(profile)
        self.drift.sync_profile(profile)
        self.calibrator.sync_profile(profile)
        self.arbiter.sync_profile(profile)
        self.smoother.update_config(
            BiasSmootherConfig(
                prior_bias_kw=profile.prior_bias_kw,
                shrinkage_pseudo_count=profile.shrinkage_pseudo_count,
                ewma_alpha=profile.ewma_alpha,
            )
        )

    @property
    def active_profile(self) -> CalibrationProfile:
        with self._lock:
            return self.ledger.get_active_profile()

    def publish_calibration(
        self,
        expected_version: int,
        updates: dict[str, Any],
        actor: str = "grid_operator",
        reason: str = "Grid dispatch parameter revision",
    ) -> VersionTransitionResult:
        with self._lock:
            result = self.ledger.publish_profile(
                expected_version=expected_version,
                updates=updates,
                actor=actor,
                reason=reason,
            )
            self._propagate_profile(result.active_profile)
            return result

    def rollback_calibration(
        self,
        target_version: int,
        expected_version: int,
        actor: str = "grid_operator",
        reason: str = "Rollback to verified calibration revision",
    ) -> VersionTransitionResult:
        with self._lock:
            result = self.ledger.rollback_to_version(
                target_version=target_version,
                expected_version=expected_version,
                actor=actor,
                reason=reason,
            )
            self._propagate_profile(result.active_profile)
            return result

    def ingest_telemetry(
        self,
        records: Iterable[RawTelemetry],
        flush_all: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            active = self.ledger.get_active_profile()
            self._propagate_profile(active)

            intake_res = self.intake.ingest(records, flush_ready=not flush_all)
            ordered = list(intake_res.accepted)
            if flush_all:
                ordered.extend(self.intake.flush_all())

            intervals: list[CalibratedInterval] = []
            decisions: list[CurtailmentDecision] = []
            drift_reports: dict[str, DriftReport] = {}
            committed_new = 0

            for reading in ordered:
                arr_stats = self.stats.observe(reading)
                norm_frame = self.normalizer.fit_transform_reading(reading)
                bias_est = self.smoother.observe_frame(norm_frame)
                drift_rep = self.drift.observe(reading)
                interval = self.calibrator.calibrate(
                    frame=norm_frame,
                    stats=arr_stats,
                    bias=bias_est,
                    forecast_kw=reading.forecast_kw,
                )
                decision = self.arbiter.decide(
                    interval=interval,
                    drift=drift_rep,
                    grid_freq_hz=reading.grid_freq_hz,
                )
                entry = self.arbiter.to_ledger_entry(decision)
                _, created = self.ledger.record_curtailment(entry)
                if created:
                    committed_new += 1

                intervals.append(interval)
                decisions.append(decision)
                drift_reports[reading.array_id] = drift_rep

            return {
                "active_calibration_version": active.version,
                "processed_count": len(ordered),
                "quarantined_count": len(intake_res.quarantined),
                "quarantined": [q.to_dict() for q in intake_res.quarantined],
                "committed_commands": committed_new,
                "latest_interval": intervals[-1].to_dict() if intervals else None,
                "latest_decision": decisions[-1].to_dict() if decisions else None,
                "drift_by_array": {k: v.to_dict() for k, v in drift_reports.items()},
            }

    def get_array_interval(self, array_id: str) -> dict[str, Any] | None:
        with self._lock:
            interval = self.calibrator.latest_interval(array_id)
            if interval is None:
                return None
            return {
                "interval": interval.to_dict(),
                "stats": self.stats.summarize(array_id).to_dict(),
                "latest_decision": (
                    self.arbiter.latest_decision(array_id).to_dict()
                    if self.arbiter.latest_decision(array_id) is not None
                    else None
                ),
                "active_calibration_version": self.active_profile.version,
            }

    def get_array_drift(self, array_id: str) -> dict[str, Any]:
        with self._lock:
            report = self.drift.evaluate(array_id)
            return {
                "drift": report.to_dict(),
                "intake_health": self.intake.array_health(array_id),
                "active_calibration_version": self.active_profile.version,
            }

    def health_status(self) -> dict[str, Any]:
        with self._lock:
            active = self.ledger.get_active_profile()
            return {
                "status": "ok",
                "plant_id": active.plant_id,
                "active_calibration_version": active.version,
                "ledger_journal_mode": self.ledger.journal_mode(),
                "module_versions": {
                    "plant_normalizer": self.normalizer.calibration_version,
                    "sky_drift": self.drift.calibration_version,
                    "interval_calib": self.calibrator.calibration_version,
                    "curtail_arbiter": self.arbiter.calibration_version,
                },
            }


def run_demo(data_dir: str | Path | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pv_calib_demo_") as tmp:
        target_dir = Path(data_dir) if data_dir is not None else Path(tmp)
        engine = SolarCalibrationEngine(data_dir=target_dir)
        try:
            base_ts = 1700028000
            records: list[RawTelemetry] = [
                RawTelemetry(
                    event_id="demo-night-01",
                    array_id="ARR-A01",
                    string_id="STR-A01-01",
                    timestamp_sec=base_ts - 120,
                    solar_elevation_deg=-6.0,
                    irradiance=0.0,
                    irradiance_unit="W/m^2",
                    forecast_power=0.0,
                    actual_power=0.0,
                    power_unit="kW",
                    inverter_status="NIGHT_STANDBY",
                    grid_freq_hz=50.0,
                ),
            ]
            # Mix W/m^2 + kW and kW/m^2 + MW across daylight steps including cloud-edge spike
            for idx in range(20):
                ts = base_ts + idx * 60
                use_metric_scaled = idx % 2 == 1
                irrad_wm2 = 620.0 + idx * 14.0 if idx != 17 else 1640.0
                fc_kw = 1550.0 + idx * 20.0
                act_kw = fc_kw - (28.0 if idx != 17 else 290.0)
                records.append(
                    RawTelemetry(
                        event_id=f"demo-day-{idx:02d}",
                        array_id="ARR-A01",
                        string_id="STR-A01-01" if idx % 3 else "STR-A01-02",
                        timestamp_sec=ts,
                        solar_elevation_deg=24.0 + idx * 0.8,
                        irradiance=irrad_wm2 / 1000.0 if use_metric_scaled else irrad_wm2,
                        irradiance_unit="kW/m^2" if use_metric_scaled else "W/m^2",
                        forecast_power=fc_kw / 1000.0 if use_metric_scaled else fc_kw,
                        actual_power=act_kw / 1000.0 if use_metric_scaled else act_kw,
                        power_unit="MW" if use_metric_scaled else "kW",
                        inverter_status="ONLINE",
                        grid_freq_hz=50.16 if idx == 17 else 50.01,
                    )
                )
            # Add duplicate and out-of-order late arrival
            records.append(records[5])
            ingest_v1 = engine.ingest_telemetry(records, flush_all=True)

            v2 = engine.publish_calibration(
                expected_version=1,
                updates={"ramp_curtail_prob_cutoff": 0.08, "reserve_margin_kw": 95.0},
                actor="dispatch_center",
                reason="Tighten summer cloud-ramp margin",
            )
            post_v2 = engine.ingest_telemetry(
                [
                    RawTelemetry(
                        event_id="demo-v2-01",
                        array_id="ARR-A01",
                        string_id="STR-A01-01",
                        timestamp_sec=base_ts + 25 * 60,
                        solar_elevation_deg=41.0,
                        irradiance=1590.0,
                        irradiance_unit="W/m^2",
                        forecast_power=2250.0,
                        actual_power=1940.0,
                        power_unit="kW",
                        inverter_status="ONLINE",
                        grid_freq_hz=50.12,
                    )
                ],
                flush_all=True,
            )
            rollback_v3 = engine.rollback_calibration(
                target_version=1,
                expected_version=2,
                actor="dispatch_center",
                reason="Revert aggressive v2 cutoff after validation",
            )
            invalidated_entries = engine.ledger.list_curtailments(
                status=CommandStatus.INVALIDATED
            )
            return {
                "health": engine.health_status(),
                "ingest_v1_summary": {
                    "processed_count": ingest_v1["processed_count"],
                    "quarantined_count": ingest_v1["quarantined_count"],
                    "latest_decision": ingest_v1["latest_decision"],
                },
                "publish_v2": v2.to_dict(),
                "post_v2_decision": post_v2["latest_decision"],
                "rollback_v3": rollback_v3.to_dict(),
                "invalidated_command_count": len(invalidated_entries),
                "array_interval": engine.get_array_interval("ARR-A01"),
                "array_drift": engine.get_array_drift("ARR-A01"),
            }
        finally:
            engine.close()


def run_bench(items: int = 1500) -> dict[str, Any]:
    count = max(100, int(items))
    rng = random.Random(202611)
    with tempfile.TemporaryDirectory(prefix="pv_calib_bench_") as tmp:
        engine = SolarCalibrationEngine(data_dir=Path(tmp))
        try:
            tracemalloc.start()
            latencies_ms: list[float] = []
            t_start = time.perf_counter()
            base_ts = 1700100000
            for idx in range(count):
                array_id = f"ARR-{idx % 4:02d}"
                string_id = f"STR-{idx % 8:02d}"
                is_night = (idx % 24) < 4
                irrad = 0.0 if is_night else max(50.0, 750.0 + rng.gauss(0.0, 140.0))
                fc = 0.0 if is_night else 1800.0 + rng.gauss(0.0, 220.0)
                act = 0.0 if is_night else fc + rng.gauss(-15.0, 42.0)
                rec = RawTelemetry(
                    event_id=f"bench-{idx:06d}",
                    array_id=array_id,
                    string_id=string_id,
                    timestamp_sec=base_ts + idx * 15,
                    solar_elevation_deg=-5.0 if is_night else 32.0,
                    irradiance=irrad,
                    irradiance_unit="W/m^2",
                    forecast_power=fc,
                    actual_power=act,
                    power_unit="kW",
                    inverter_status="NIGHT_STANDBY" if is_night else "ONLINE",
                    grid_freq_hz=50.0 + rng.gauss(0.0, 0.03),
                )
                t0 = time.perf_counter()
                engine.ingest_telemetry([rec], flush_all=True)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            latencies_ms.sort()
            p95_idx = min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))
            p95_ms = latencies_ms[p95_idx]
            throughput = count / max(1e-6, elapsed_ms / 1000.0)

            return {
                "items": count,
                "elapsed_ms": round(elapsed_ms, 3),
                "throughput_per_sec": round(throughput, 2),
                "p95_latency_ms": round(p95_ms, 4),
                "peak_memory_bytes": int(peak_bytes),
                "active_calibration_version": engine.active_profile.version,
                "bounded_memory_ok": peak_bytes < 128 * 1024 * 1024,
            }
        finally:
            engine.close()


def run_fuzz(seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)

    # 1. Extreme irradiance & tail overflow protection
    extreme_finite_ok = True
    extreme_ood_count = 0
    with tempfile.TemporaryDirectory(prefix="pv_calib_fuzz_") as tmp:
        engine = SolarCalibrationEngine(data_dir=Path(tmp))
        try:
            base_ts = 1700200000
            for i in range(30):
                irrad = 18000.0 if i % 5 == 0 else rng.uniform(500.0, 1200.0)
                fc = 2000.0
                act = 2000.0 + (rng.choice([-1.0, 1.0]) * 1850.0 if i % 5 == 0 else rng.gauss(0.0, 25.0))
                res = engine.ingest_telemetry(
                    [
                        RawTelemetry(
                            event_id=f"fuzz-ext-{i}",
                            array_id="ARR-FUZZ",
                            string_id="STR-F01",
                            timestamp_sec=base_ts + i * 60,
                            solar_elevation_deg=45.0,
                            irradiance=irrad,
                            irradiance_unit="W/m^2",
                            forecast_power=fc,
                            actual_power=act,
                            power_unit="kW",
                            inverter_status="ONLINE",
                            grid_freq_hz=50.02,
                        )
                    ],
                    flush_all=True,
                )
                iv = res["latest_interval"]
                if iv is None:
                    extreme_finite_ok = False
                else:
                    nums = [
                        iv["exceedance_prob"],
                        iv["effective_std_kw"],
                        iv["lower_bound_kw"],
                        iv["upper_bound_kw"],
                        iv["standardized_z"],
                    ]
                    if not all(math.isfinite(x) for x in nums) or not (0.0 <= iv["exceedance_prob"] <= 1.0):
                        extreme_finite_ok = False
                    if iv["is_ood"]:
                        extreme_ood_count += 1

            # 2. Night zero-variance & fault resilience
            night_records = [
                RawTelemetry(
                    event_id=f"fuzz-night-{i}",
                    array_id="ARR-NIGHT",
                    string_id="STR-N01",
                    timestamp_sec=base_ts + i * 60,
                    solar_elevation_deg=-10.0,
                    irradiance=0.0,
                    irradiance_unit="W/m^2",
                    forecast_power=0.0,
                    actual_power=0.0,
                    power_unit="kW",
                    inverter_status="NIGHT_STANDBY",
                    grid_freq_hz=50.0,
                )
                for i in range(25)
            ]
            night_res = engine.ingest_telemetry(night_records, flush_all=True)
            night_drift = engine.get_array_drift("ARR-NIGHT")["drift"]
            night_ok = (
                math.isfinite(night_drift["composite_drift_score"])
                and not night_drift["is_alert"]
                and night_res["latest_interval"]["exceedance_prob"] == 0.0
            )
        finally:
            engine.close()

    # 3. Affine invariance check
    raw_series = [rng.gauss(12.5, 4.3) for _ in range(80)]
    scaled_series = [3.7 * x + 1_000_000.0 for x in raw_series]
    z_raw, _, _ = PlantNormalizer.standardize_affine_invariant(raw_series)
    z_scaled, _, _ = PlantNormalizer.standardize_affine_invariant(scaled_series)
    max_affine_diff = max(abs(a - b) for a, b in zip(z_raw, z_scaled))

    # 4. Permutation & random chunk-merge invariance under huge offset (1e9 + delta)
    huge_pairs = [(1e9 + rng.gauss(0.0, 5.0), 1e9 + rng.gauss(0.0, 8.0)) for _ in range(120)]
    whole = BivariateOnlineAccumulator()
    whole.update_many(huge_pairs)

    shuffled = list(huge_pairs)
    rng.shuffle(shuffled)
    shards: list[BivariateOnlineAccumulator] = []
    idx = 0
    while idx < len(shuffled):
        step = rng.randint(1, 17)
        shard = BivariateOnlineAccumulator()
        shard.update_many(shuffled[idx : idx + step])
        shards.append(shard)
        idx += step
    merged = BivariateOnlineAccumulator.combine(shards)
    var_diff = abs(whole.variance_x() - merged.variance_x())
    cov_diff = abs(whole.covariance() - merged.covariance())

    all_passed = (
        extreme_finite_ok
        and extreme_ood_count >= 6
        and night_ok
        and max_affine_diff < 1e-8
        and var_diff < 1e-7
        and cov_diff < 1e-7
    )
    return {
        "seed": seed,
        "all_invariants_passed": all_passed,
        "extreme_irradiance": {
            "finite_ok": extreme_finite_ok,
            "ood_flagged_count": extreme_ood_count,
        },
        "night_zero_variance": {
            "resilient_ok": night_ok,
        },
        "affine_invariance": {
            "max_abs_diff": max_affine_diff,
            "passed": max_affine_diff < 1e-8,
        },
        "permutation_chunk_merge": {
            "variance_abs_diff": var_diff,
            "covariance_abs_diff": cov_diff,
            "shard_count": len(shards),
            "passed": var_diff < 1e-7 and cov_diff < 1e-7,
        },
    }
