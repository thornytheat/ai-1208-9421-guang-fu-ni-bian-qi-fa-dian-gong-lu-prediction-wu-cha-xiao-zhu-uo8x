from __future__ import annotations

import math
import unittest

from pv_inverter_calib.curtail_arbiter import (
    ArbiterErrorCode,
    CurtailAction,
    CurtailmentArbiter,
    StaleVersionError,
)
from pv_inverter_calib.interval_calib import CalibratedInterval, OodAnomalyFlag
from pv_inverter_calib.sky_drift import DriftReport, DriftStatus
from pv_inverter_calib.solar_ledger import default_calibration_profile


def _interval(
    version: int = 1,
    exc_prob: float = 0.03,
    center_kw: float = 1800.0,
    ood_flag: OodAnomalyFlag = OodAnomalyFlag.NORMAL,
    active: bool = True,
) -> CalibratedInterval:
    return CalibratedInterval(
        array_id="ARR-A01",
        string_id="STR-01",
        timestamp_sec=1700060000,
        calibration_version=version,
        forecast_kw=center_kw,
        bias_adjusted_center_kw=center_kw,
        effective_std_kw=45.0,
        lower_bound_kw=max(0.0, center_kw - 90.0),
        upper_bound_kw=center_kw + 90.0,
        reserve_margin_kw=120.0,
        exceedance_prob=exc_prob,
        log_exceedance_prob=math.log(max(1e-12, exc_prob)),
        standardized_z=1.0,
        irradiance_wm2=850.0,
        clear_sky_index=1.0,
        ood_flag=ood_flag,
        is_ood=(ood_flag not in {OodAnomalyFlag.NORMAL, OodAnomalyFlag.DEGENERATE_NIGHT_OR_FLAT}),
        is_daylight_active=active,
    )


def _drift(version: int = 1, alert: bool = False) -> DriftReport:
    return DriftReport(
        array_id="ARR-A01",
        calibration_version=version,
        status=DriftStatus.DRIFT_ALERT if alert else DriftStatus.STABLE,
        baseline_daylight_count=40,
        active_daylight_count=30,
        skipped_night_or_fault_count=10,
        irradiance_js_norm=0.35 if alert else 0.02,
        irradiance_psi=0.45 if alert else 0.03,
        residual_js_norm=0.40 if alert else 0.02,
        residual_psi=0.50 if alert else 0.03,
        residual_median_shift_kw=-120.0 if alert else 2.0,
        composite_drift_score=0.38 if alert else 0.02,
        alert_threshold=0.18,
        is_alert=alert,
    )


class TestCurtailArbiter(unittest.TestCase):
    def test_nominal_clear_sky_dispatch(self) -> None:
        arbiter = CurtailmentArbiter(default_calibration_profile())
        dec = arbiter.decide(_interval(exc_prob=0.02), _drift(alert=False), grid_freq_hz=50.01)
        self.assertEqual(dec.action, CurtailAction.DISPATCH_NOMINAL)
        self.assertEqual(dec.curtail_kw, 0.0)
        self.assertEqual(dec.target_export_kw, 1800.0)

    def test_drift_alert_alone_raises_reserve_buffer(self) -> None:
        # Low tail risk, calm frequency, no OOD: only the drift alert changes
        # the dispatch recommendation from nominal to a reserve hold.
        arbiter = CurtailmentArbiter(default_calibration_profile())
        nominal = arbiter.decide(
            _interval(exc_prob=0.03), _drift(alert=False), grid_freq_hz=50.01
        )
        self.assertEqual(nominal.action, CurtailAction.DISPATCH_NOMINAL)

        drifted = arbiter.decide(
            _interval(exc_prob=0.03), _drift(alert=True), grid_freq_hz=50.01
        )
        self.assertEqual(drifted.action, CurtailAction.RESERVE_BUFFER)
        self.assertEqual(drifted.curtail_kw, 0.0)
        self.assertEqual(drifted.reason_code, "DRIFT_ALERT_RESERVE_BUFFER")
        self.assertTrue(drifted.drift_alert)

    def test_gated_watch_without_alert_keeps_nominal_dispatch(self) -> None:
        # A WATCH report (irradiance-only movement, residual-evidence gate
        # blocking the alert) must not change dispatch.
        arbiter = CurtailmentArbiter(default_calibration_profile())
        watch = DriftReport(
            array_id="ARR-A01",
            calibration_version=1,
            status=DriftStatus.WATCH,
            baseline_daylight_count=40,
            active_daylight_count=30,
            skipped_night_or_fault_count=10,
            irradiance_js_norm=0.55,
            irradiance_psi=0.6,
            residual_js_norm=0.09,
            residual_psi=0.06,
            residual_median_shift_kw=0.3,
            composite_drift_score=0.24,
            alert_threshold=0.18,
            is_alert=False,
            has_residual_evidence=False,
        )
        dec = arbiter.decide(_interval(exc_prob=0.03), watch, grid_freq_hz=50.01)
        self.assertEqual(dec.action, CurtailAction.DISPATCH_NOMINAL)
        self.assertFalse(dec.drift_alert)

    def test_cloud_edge_transient_guard_avoids_over_curtailment_under_calm_frequency(self) -> None:
        arbiter = CurtailmentArbiter(default_calibration_profile())
        iv = _interval(exc_prob=0.22, ood_flag=OodAnomalyFlag.CLOUD_EDGE_IRRADIANCE_SPIKE)
        dec = arbiter.decide(iv, _drift(alert=False), grid_freq_hz=50.02)
        self.assertEqual(dec.action, CurtailAction.RESERVE_BUFFER)
        self.assertEqual(dec.curtail_kw, 0.0)
        self.assertEqual(dec.reason_code, "CLOUD_EDGE_TRANSIENT_BUFFER")

    def test_elevated_exceedance_triggers_ramp_curtail(self) -> None:
        arbiter = CurtailmentArbiter(default_calibration_profile())
        dec = arbiter.decide(_interval(exc_prob=0.18), _drift(alert=False), grid_freq_hz=50.08)
        self.assertEqual(dec.action, CurtailAction.RAMP_CURTAIL)
        self.assertGreater(dec.curtail_kw, 0.0)
        self.assertLess(dec.target_export_kw, 1800.0)

    def test_severe_over_frequency_triggers_emergency_clip(self) -> None:
        arbiter = CurtailmentArbiter(default_calibration_profile())
        dec = arbiter.decide(_interval(exc_prob=0.35), _drift(alert=True), grid_freq_hz=50.28)
        self.assertEqual(dec.action, CurtailAction.EMERGENCY_CLIP)
        self.assertGreater(dec.curtail_kw, 400.0)

    def test_under_frequency_prevents_aggressive_curtailment(self) -> None:
        arbiter = CurtailmentArbiter(default_calibration_profile())
        dec = arbiter.decide(_interval(exc_prob=0.24), _drift(alert=True), grid_freq_hz=49.85)
        self.assertEqual(dec.action, CurtailAction.RESERVE_BUFFER)
        self.assertEqual(dec.curtail_kw, 0.0)
        self.assertEqual(dec.reason_code, "UNDER_FREQ_RESERVE_HOLD")

    def test_stale_calibration_version_rejected_strictly(self) -> None:
        prof1 = default_calibration_profile()
        prof2 = type(prof1)(**{**prof1.to_dict(), "version": 2})
        arbiter = CurtailmentArbiter(prof2)
        with self.assertRaises(StaleVersionError) as ctx:
            arbiter.decide(_interval(version=1), _drift(version=2), grid_freq_hz=50.0)
        self.assertEqual(ctx.exception.code, ArbiterErrorCode.STALE_CALIBRATION_VERSION)

        with self.assertRaises(StaleVersionError):
            arbiter.decide(_interval(version=2), _drift(version=1), grid_freq_hz=50.0)

    def test_deterministic_command_key_and_ledger_entry_conversion(self) -> None:
        arbiter = CurtailmentArbiter(default_calibration_profile())
        d1 = arbiter.decide(_interval(exc_prob=0.18), _drift(alert=False), grid_freq_hz=50.08)
        d2 = arbiter.decide(_interval(exc_prob=0.18), _drift(alert=False), grid_freq_hz=50.08)
        self.assertEqual(d1.command_key, d2.command_key)
        entry = arbiter.to_ledger_entry(d1)
        self.assertEqual(entry.command_key, d1.command_key)
        self.assertEqual(entry.calibration_version, 1)


if __name__ == "__main__":
    unittest.main()
