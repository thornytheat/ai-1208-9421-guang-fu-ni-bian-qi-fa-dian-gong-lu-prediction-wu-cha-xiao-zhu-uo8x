from __future__ import annotations

import math
import random
import unittest

from pv_inverter_calib.irrad_stream import HarmonizedReading, TelemetryState
from pv_inverter_calib.sky_drift import (
    DriftStatus,
    DriftWindowConfig,
    SkyDriftMonitor,
    compute_smoothed_js_psi,
)
from pv_inverter_calib.solar_ledger import default_calibration_profile


def _reading(
    idx: int,
    irrad_wm2: float,
    residual_kw: float,
    state: TelemetryState = TelemetryState.VALID,
    elev: float = 35.0,
) -> HarmonizedReading:
    return HarmonizedReading(
        event_id=f"dr-{idx}",
        array_id="ARR-A01",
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


class TestSkyDrift(unittest.TestCase):
    def test_empty_bins_and_constant_zero_output_immune_to_nan(self) -> None:
        js_const, psi_const = compute_smoothed_js_psi([0.0] * 30, [0.0] * 30)
        self.assertEqual(js_const, 0.0)
        self.assertEqual(psi_const, 0.0)

        # Disjoint supports leave many empty bins; Dirichlet smoothing must keep JS/PSI finite
        js_disj, psi_disj = compute_smoothed_js_psi([100.0] * 20, [900.0] * 20, num_bins=8, dirichlet_alpha=0.5)
        self.assertTrue(math.isfinite(js_disj))
        self.assertTrue(math.isfinite(psi_disj))
        self.assertGreater(js_disj, 0.5)
        self.assertLessEqual(js_disj, 1.0)

    def test_bisect_binning_matches_linear_reference_on_boundaries(self) -> None:
        from pv_inverter_calib.sky_drift.service import _smoothed_histogram_edges

        rng = random.Random(909)
        edges = [0.0, 1.0, 2.5, 4.0, 7.0, 10.0]
        # Include exact edge values and values just inside/outside each boundary.
        values = [edges[i] + delta for i in range(len(edges)) for delta in (-1e-12, 0.0, 1e-12)]
        values += [rng.uniform(0.0, 10.0) for _ in range(500)]

        def linear_bins(vals, edge_list, alpha):
            n = len(edge_list) - 1
            counts = [alpha] * n
            for v in vals:
                placed = n - 1
                for i in range(n - 1):
                    if v <= edge_list[i + 1]:
                        placed = i
                        break
                counts[placed] += 1.0
            total = sum(counts)
            return [c / total for c in counts]

        expected = linear_bins(values, edges, 0.5)
        actual = _smoothed_histogram_edges(values, edges, 0.5)
        for e, a in zip(expected, actual):
            self.assertAlmostEqual(e, a, places=12)
        # The maximum value must land in the final bin regardless of path.
        self.assertTrue(actual[-1] > actual[0] or values[-1] >= edges[-1])

    def test_night_zero_and_trip_readings_are_gated_out(self) -> None:
        mon = SkyDriftMonitor(
            default_calibration_profile(),
            DriftWindowConfig(baseline_size=20, active_size=20, min_daylight_samples=8),
        )
        for i in range(40):
            mon.observe(_reading(i, 0.0, 0.0, state=TelemetryState.NIGHT_ZERO, elev=-8.0))
        mon.observe(_reading(41, 800.0, 0.0, state=TelemetryState.INVERTER_TRIP, elev=30.0))

        rep = mon.evaluate("ARR-A01")
        self.assertEqual(rep.status, DriftStatus.INSUFFICIENT_DAYLIGHT)
        self.assertEqual(rep.baseline_daylight_count, 0)
        self.assertEqual(rep.active_daylight_count, 0)
        self.assertEqual(rep.skipped_night_or_fault_count, 41)
        self.assertFalse(rep.is_alert)

    def test_stationary_daylight_distribution_remains_stable(self) -> None:
        rng = random.Random(101)
        mon = SkyDriftMonitor(
            default_calibration_profile(),
            DriftWindowConfig(baseline_size=40, active_size=30, min_daylight_samples=12),
        )
        for i in range(70):
            mon.observe(_reading(i, 780.0 + rng.gauss(0.0, 35.0), rng.gauss(-5.0, 18.0)))
        rep = mon.evaluate("ARR-A01")
        self.assertEqual(rep.status, DriftStatus.STABLE)
        self.assertFalse(rep.is_alert)
        self.assertLess(rep.composite_drift_score, rep.alert_threshold)

    def test_severe_cloud_regime_and_residual_shift_triggers_alert(self) -> None:
        rng = random.Random(202)
        mon = SkyDriftMonitor(
            default_calibration_profile(),
            DriftWindowConfig(baseline_size=30, active_size=25, min_daylight_samples=10),
        )
        for i in range(30):
            mon.observe(_reading(i, 880.0 + rng.gauss(0.0, 20.0), rng.gauss(0.0, 12.0)))
        for j in range(25):
            mon.observe(_reading(30 + j, 280.0 + rng.gauss(0.0, 30.0), rng.gauss(-260.0, 20.0)))

        rep = mon.evaluate("ARR-A01")
        self.assertEqual(rep.status, DriftStatus.DRIFT_ALERT)
        self.assertTrue(rep.is_alert)
        self.assertGreater(rep.composite_drift_score, rep.alert_threshold)
        self.assertLess(rep.residual_median_shift_kw, -150.0)

    def test_interleaved_night_does_not_cause_false_drift_on_steady_daylight(self) -> None:
        rng = random.Random(303)
        mon = SkyDriftMonitor(
            default_calibration_profile(),
            DriftWindowConfig(baseline_size=30, active_size=25, min_daylight_samples=10),
        )
        idx = 0
        for cycle in range(60):
            mon.observe(_reading(idx, 720.0 + rng.gauss(0.0, 25.0), rng.gauss(0.0, 15.0)))
            idx += 1
            if cycle % 3 == 0:
                for _ in range(5):
                    mon.observe(_reading(idx, 0.0, 0.0, state=TelemetryState.NIGHT_ZERO, elev=-10.0))
                    idx += 1
        rep = mon.evaluate("ARR-A01")
        self.assertEqual(rep.status, DriftStatus.STABLE)
        self.assertFalse(rep.is_alert)
        self.assertGreaterEqual(rep.skipped_night_or_fault_count, 80)

    def test_calibration_profile_version_and_threshold_propagation(self) -> None:
        prof1 = default_calibration_profile()
        mon = SkyDriftMonitor(prof1, DriftWindowConfig(baseline_size=20, active_size=20, min_daylight_samples=8))
        mon.seed_baseline("ARR-A01", [800.0 + i * 2.0 for i in range(20)], [0.0 + (i % 5) * 3.0 for i in range(20)])
        for i in range(20):
            # Irradiance regime shifts while the residual distribution stays the
            # same (no systematic offset): the morning ramp must not alert.
            mon.observe(_reading(i, 620.0 + i * 3.0, 0.0 + (i % 5) * 3.0))
        rep1 = mon.evaluate("ARR-A01")
        self.assertEqual(rep1.calibration_version, 1)

        prof2 = type(prof1)(**{**prof1.to_dict(), "version": 4, "drift_alert_threshold": 0.05})
        mon.sync_profile(prof2)
        rep2 = mon.evaluate("ARR-A01")
        self.assertEqual(rep2.calibration_version, 4)
        self.assertEqual(rep2.alert_threshold, 0.05)
        # Even with a very low threshold, irradiance-only movement must not alert;
        # it remains a WATCH without residual evidence.
        self.assertEqual(rep2.status, DriftStatus.WATCH)
        self.assertFalse(rep2.is_alert)
        self.assertFalse(rep2.has_residual_evidence)

    def test_low_threshold_alerts_once_residual_shift_is_present(self) -> None:
        prof1 = default_calibration_profile()
        mon = SkyDriftMonitor(prof1, DriftWindowConfig(baseline_size=20, active_size=20, min_daylight_samples=8))
        mon.seed_baseline("ARR-A01", [800.0 + i * 2.0 for i in range(20)], [0.0 + (i % 5) * 3.0 for i in range(20)])
        for i in range(20):
            mon.observe(_reading(i, 620.0 + i * 3.0, -95.0 + (i % 5) * 3.0))
        prof2 = type(prof1)(**{**prof1.to_dict(), "version": 4, "drift_alert_threshold": 0.05})
        mon.sync_profile(prof2)
        rep = mon.evaluate("ARR-A01")
        self.assertEqual(rep.calibration_version, 4)
        self.assertTrue(rep.has_residual_evidence)
        self.assertEqual(rep.status, DriftStatus.DRIFT_ALERT)
        self.assertTrue(rep.is_alert)


if __name__ == "__main__":
    unittest.main()
