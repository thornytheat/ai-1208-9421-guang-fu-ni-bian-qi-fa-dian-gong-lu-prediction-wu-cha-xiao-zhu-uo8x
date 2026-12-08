from __future__ import annotations

import random
import threading
import unittest

from pv_inverter_calib.irrad_stream import HarmonizedReading, TelemetryState
from pv_inverter_calib.sky_drift import (
    BaselineSupport,
    DriftStatus,
    DriftWindowConfig,
    SkyDriftMonitor,
)
from pv_inverter_calib.solar_ledger import default_calibration_profile


def _reading(
    idx: int,
    irrad_wm2: float,
    residual_kw: float,
    array_id: str = "ARR-A01",
    state: TelemetryState = TelemetryState.VALID,
    elev: float = 35.0,
    event_id: str | None = None,
) -> HarmonizedReading:
    return HarmonizedReading(
        event_id=event_id or f"ev-{idx}",
        array_id=array_id,
        string_id="STR-01",
        timestamp_sec=1700050000 + idx * 60,
        solar_elevation_deg=elev,
        irradiance_wm2=irrad_wm2,
        forecast_kw=1500.0,
        actual_kw=1500.0 + residual_kw,
        residual_kw=residual_kw,
        state=state,
        inverter_status="ONLINE" if state is TelemetryState.VALID else "NIGHT_STANDBY",
        grid_freq_hz=50.0,
        rated_capacity_kw=2500.0,
        late_arrival_sec=0,
        source_irradiance_unit="W/m^2",
        source_power_unit="kW",
    )


class TestResidualEvidenceGating(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DriftWindowConfig(baseline_size=30, active_size=25, min_daylight_samples=10)

    def test_solar_ramp_with_unchanged_residual_does_not_alert(self) -> None:
        rng = random.Random(7)
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        for i in range(30):
            mon.observe(_reading(i, 400.0 + i * 4.0 + rng.gauss(0.0, 15.0), rng.gauss(0.0, 12.0)))
        for j in range(25):
            mon.observe(
                _reading(30 + j, 700.0 + j * 8.0 + rng.gauss(0.0, 15.0), rng.gauss(0.0, 12.0))
            )
        rep = mon.evaluate("ARR-A01")
        self.assertGreater(rep.irradiance_js_norm, 0.4)
        self.assertFalse(rep.has_residual_evidence)
        self.assertFalse(rep.is_alert)
        self.assertEqual(rep.status, DriftStatus.WATCH)
        self.assertEqual(rep.retracted_daylight_count, 0)

    def test_persistent_soiling_under_generation_still_alerts(self) -> None:
        rng = random.Random(8)
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        for i in range(30):
            mon.observe(_reading(i, 800.0 + rng.gauss(0.0, 20.0), rng.gauss(0.0, 12.0)))
        for j in range(25):
            mon.observe(_reading(30 + j, 790.0 + rng.gauss(0.0, 20.0), rng.gauss(-180.0, 14.0)))
        rep = mon.evaluate("ARR-A01")
        self.assertTrue(rep.has_residual_evidence)
        self.assertEqual(rep.status, DriftStatus.DRIFT_ALERT)
        self.assertTrue(rep.is_alert)
        self.assertLess(rep.residual_median_shift_kw, -150.0)

    def test_residual_variance_widening_without_mean_shift_still_alerts(self) -> None:
        # Irradiance regime is steady; only the residual spread doubles. That is
        # genuine forecast-error drift and must not be suppressed by the
        # irradiance-only false-alarm guard.
        rng = random.Random(12)
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        for i in range(30):
            mon.observe(_reading(i, 800.0 + rng.gauss(0.0, 18.0), rng.gauss(0.0, 10.0)))
        for j in range(25):
            mon.observe(_reading(30 + j, 802.0 + rng.gauss(0.0, 18.0), rng.gauss(0.0, 30.0)))
        rep = mon.evaluate("ARR-A01")
        self.assertTrue(rep.has_residual_evidence)
        self.assertEqual(rep.status, DriftStatus.DRIFT_ALERT)
        self.assertTrue(rep.is_alert)
        self.assertAlmostEqual(rep.residual_median_shift_kw, 0.0, delta=25.0)


class TestRetractionReplay(unittest.TestCase):
    def setUp(self) -> None:
        # Horizon (baseline+active) must cover every sample the tests withdraw.
        self.cfg = DriftWindowConfig(baseline_size=48, active_size=32, min_daylight_samples=6)

    def _feed(self, mon: SkyDriftMonitor, readings: list[HarmonizedReading]) -> None:
        for r in readings:
            mon.observe(r)

    def test_post_retraction_matches_fresh_replay_of_survivors(self) -> None:
        rng = random.Random(99)
        readings = [
            _reading(
                i,
                500.0 + (i % 40) * 18.0 + rng.gauss(0.0, 12.0),
                rng.gauss(-20.0 if i >= 40 else 0.0, 14.0),
            )
            for i in range(80)
        ]

        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        self._feed(mon, readings)

        # Withdraw a spread of inaccurate observations from both windows.
        withdrawn = [readings[i].event_id for i in (42, 47, 53, 60, 66, 71)]
        result = mon.retract_observations("ARR-A01", withdrawn)
        self.assertEqual(set(result.removed_daylight_event_ids), set(withdrawn))
        self.assertEqual(result.unknown_event_ids, ())

        # Independent replay fed only the surviving valid observations.
        replay = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        survivors = [r for r in readings if r.event_id not in set(withdrawn)]
        self._feed(replay, survivors)

        post = result.report
        ref = replay.evaluate("ARR-A01")
        for field in (
            "status",
            "baseline_daylight_count",
            "active_daylight_count",
            "irradiance_js_norm",
            "irradiance_psi",
            "residual_js_norm",
            "residual_psi",
            "residual_median_shift_kw",
            "composite_drift_score",
            "is_alert",
        ):
            self.assertEqual(getattr(post, field), getattr(ref, field), field)
        self.assertEqual(post.retracted_daylight_count, len(withdrawn))

    def test_retracting_alert_driving_samples_clears_alert(self) -> None:
        rng = random.Random(202)
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        readings = [
            _reading(i, 880.0 + rng.gauss(0.0, 20.0), rng.gauss(0.0, 12.0)) for i in range(30)
        ]
        readings += [
            _reading(30 + j, 280.0 + rng.gauss(0.0, 30.0), rng.gauss(-260.0, 20.0))
            for j in range(25)
        ]
        self._feed(mon, readings)
        self.assertTrue(mon.evaluate("ARR-A01").is_alert)

        active_ids = [r.event_id for r in readings[30:]]
        result = mon.retract_observations("ARR-A01", active_ids)
        self.assertFalse(result.report.is_alert)
        self.assertEqual(result.report.active_daylight_count, 0)
        self.assertEqual(
            result.report.status,
            DriftStatus.INSUFFICIENT_DAYLIGHT,
        )

    def test_skipping_night_samples_and_withdrawing_them(self) -> None:
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        for i in range(10):
            mon.observe(_reading(i, 0.0, 0.0, state=TelemetryState.NIGHT_ZERO, elev=-8.0))
        self.assertEqual(mon.evaluate("ARR-A01").skipped_night_or_fault_count, 10)

        result = mon.retract_observation("ARR-A01", "ev-3")
        self.assertEqual(result.removed_skipped_event_ids, ("ev-3",))
        self.assertEqual(result.report.skipped_night_or_fault_count, 9)
        self.assertEqual(result.removed_daylight_event_ids, ())

    def test_unknown_event_id_is_reported_not_raised(self) -> None:
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        mon.observe(_reading(0, 800.0, 1.0))
        result = mon.retract_observations("ARR-A01", ["ev-0", "ghost-id"])
        self.assertEqual(result.removed_daylight_event_ids, ("ev-0",))
        self.assertEqual(result.unknown_event_ids, ("ghost-id",))

    def test_double_retraction_is_idempotent(self) -> None:
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        for i in range(12):
            mon.observe(_reading(i, 700.0 + i, 5.0))
        first = mon.retract_observations("ARR-A01", ["ev-4", "ev-4", "ev-5"])
        self.assertEqual(first.requested_event_ids, ("ev-4", "ev-5"))
        second = mon.retract_observation("ARR-A01", "ev-4")
        self.assertEqual(second.unknown_event_ids, ("ev-4",))
        self.assertEqual(second.report.to_dict(), first.report.to_dict())

    def test_duplicate_daylight_event_id_is_not_double_counted(self) -> None:
        mon = SkyDriftMonitor(default_calibration_profile(), self.cfg)
        r = _reading(0, 700.0, 5.0)
        mon.observe(r)
        mon.observe(r)
        rep = mon.evaluate("ARR-A01")
        self.assertEqual(rep.baseline_daylight_count, 1)


class TestBaselineSupport(unittest.TestCase):
    def test_sparse_unrelated_baseline_cannot_back_alert(self) -> None:
        # A sparse retained baseline (fewer than min_daylight_samples) in an
        # irradiance regime unrelated to the active window cannot back an alert,
        # even though the active window clearly carries a residual shift.
        cfg = DriftWindowConfig(
            baseline_size=4,
            active_size=20,
            min_daylight_samples=6,
            min_comparable_baseline=2,
        )
        rng = random.Random(55)
        mon = SkyDriftMonitor(default_calibration_profile(), cfg)
        mon.seed_baseline(
            "ARR-A01",
            [950.0 + rng.gauss(0.0, 12.0) for _ in range(4)],
            [rng.gauss(0.0, 8.0) for _ in range(4)],
        )
        for j in range(20):
            mon.observe(
                _reading(500 + j, 250.0 + rng.gauss(0.0, 15.0), rng.gauss(-220.0, 12.0))
            )
        rep = mon.evaluate("ARR-A01")
        self.assertLess(rep.baseline_daylight_count, cfg.min_daylight_samples)
        self.assertGreaterEqual(rep.active_daylight_count, cfg.min_daylight_samples)
        self.assertEqual(rep.baseline_support, BaselineSupport.INSUFFICIENT_COMPARABLE)
        self.assertEqual(rep.comparable_baseline_count, 0)
        self.assertTrue(rep.has_residual_evidence)
        self.assertFalse(rep.is_alert)
        # The shift is still surfaced as WATCH rather than silently dropped.
        self.assertEqual(rep.status, DriftStatus.WATCH)

    def test_sparse_but_comparable_baseline_still_supports_under_generation_alert(self) -> None:
        # A sparse baseline in the same irradiance regime still qualifies as a
        # reference, so sustained under-generation must not be missed.
        cfg = DriftWindowConfig(
            baseline_size=4,
            active_size=20,
            min_daylight_samples=6,
            min_comparable_baseline=2,
        )
        rng = random.Random(77)
        mon = SkyDriftMonitor(default_calibration_profile(), cfg)
        mon.seed_baseline(
            "ARR-A01",
            [800.0 + rng.gauss(0.0, 12.0) for _ in range(4)],
            [rng.gauss(0.0, 8.0) for _ in range(4)],
        )
        for j in range(20):
            mon.observe(
                _reading(500 + j, 805.0 + rng.gauss(0.0, 15.0), rng.gauss(-200.0, 12.0))
            )
        rep = mon.evaluate("ARR-A01")
        self.assertLess(rep.baseline_daylight_count, cfg.min_daylight_samples)
        self.assertEqual(rep.baseline_support, BaselineSupport.SUPPORTED)
        self.assertGreaterEqual(rep.comparable_baseline_count, cfg.min_comparable_baseline)
        self.assertTrue(rep.has_residual_evidence)
        self.assertEqual(rep.status, DriftStatus.DRIFT_ALERT)
        self.assertTrue(rep.is_alert)


class TestDriftConcurrency(unittest.TestCase):
    def test_concurrent_retract_and_observe_never_uses_tombstoned_evidence(self) -> None:
        cfg = DriftWindowConfig(baseline_size=40, active_size=30, min_daylight_samples=8)
        mon = SkyDriftMonitor(default_calibration_profile(), cfg)
        for i in range(60):
            mon.observe(_reading(i, 700.0 + (i % 20) * 10.0, float(i % 7) - 3.0))

        errors: list[BaseException] = []

        def producer() -> None:
            try:
                for k in range(400):
                    mon.observe(
                        _reading(
                            1000 + k,
                            700.0 + (k % 20) * 10.0,
                            float(k % 7) - 3.0,
                            event_id=f"par-{k}",
                        )
                    )
            except BaseException as exc:  # pragma: no cover - failure capture
                errors.append(exc)

        def retractor() -> None:
            try:
                for k in range(0, 400, 3):
                    mon.retract_observation("ARR-A01", f"par-{k}")
            except BaseException as exc:  # pragma: no cover - failure capture
                errors.append(exc)

        threads = [
            threading.Thread(target=producer),
            threading.Thread(target=retractor),
            threading.Thread(target=retractor),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        self.assertEqual(errors, [])
        rep = mon.evaluate("ARR-A01")
        self.assertTrue(math_finite_report(rep))

        win = mon._windows["ARR-A01"]
        # Tombstoned evidence never reaches the live windows, and the windows
        # contain exactly the non-tombstoned journal entries (bounded eviction
        # may drop both live and tombstoned entries beyond the horizon).
        live_journal_count = sum(1 for flag in win.journal_tombstoned if not flag)
        self.assertEqual(
            len(win.baseline_irrad) + len(win.active_irrad),
            live_journal_count,
        )

        # Deterministic replay equivalence under contention: replay every
        # surviving journal entry into a fresh monitor and compare reports.
        replay = SkyDriftMonitor(default_calibration_profile(), cfg)
        for event_id, irradiance, residual, tombstoned in zip(
            win.journal_event_ids,
            win.journal_irrad,
            win.journal_res,
            win.journal_tombstoned,
        ):
            if tombstoned:
                continue
            replay.observe(
                _reading(
                    0,
                    irradiance,
                    residual,
                    event_id=event_id,
                )
            )
        ref = replay.evaluate("ARR-A01")
        for field in (
            "baseline_daylight_count",
            "active_daylight_count",
            "irradiance_js_norm",
            "residual_js_norm",
            "residual_psi",
            "residual_median_shift_kw",
            "composite_drift_score",
            "is_alert",
            "status",
        ):
            self.assertEqual(getattr(rep, field), getattr(ref, field), field)


def math_finite_report(rep) -> bool:
    import math

    return all(
        math.isfinite(v)
        for v in (
            rep.irradiance_js_norm,
            rep.irradiance_psi,
            rep.residual_js_norm,
            rep.residual_psi,
            rep.residual_median_shift_kw,
            rep.composite_drift_score,
        )
    )


if __name__ == "__main__":
    unittest.main()
