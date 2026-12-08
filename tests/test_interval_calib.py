from __future__ import annotations

import math
import unittest

from pv_inverter_calib.bias_smoother import BiasEstimate
from pv_inverter_calib.interval_calib import (
    IntervalCalibrator,
    OodAnomalyFlag,
    stable_log_normal_tail,
    stable_logsumexp,
    stable_sigmoid,
)
from pv_inverter_calib.plant_normalizer import ElevationBand, NormalizedTelemetryFrame
from pv_inverter_calib.residual_stats import AccumulatorSnapshot, ArrayStatsSummary, StatsRegime
from pv_inverter_calib.solar_ledger import default_calibration_profile


def _mock_inputs(
    irrad: float = 800.0,
    csi: float = 1.0,
    residual_kw: float = -25.0,
    std_kw: float = 40.0,
    active: bool = True,
    regime: StatsRegime = StatsRegime.HEALTHY,
) -> tuple[NormalizedTelemetryFrame, ArrayStatsSummary, BiasEstimate]:
    frame = NormalizedTelemetryFrame(
        event_id="ic-1",
        array_id="ARR-A01",
        string_id="STR-01",
        timestamp_sec=1700030000,
        calibration_version=1,
        elevation_band=ElevationBand.MID_SUN if active else ElevationBand.NIGHT,
        capacity_pu_residual=residual_kw / 2500.0,
        standardized_residual=residual_kw / max(1.0, std_kw),
        clear_sky_index=csi,
        irradiance_zscore=0.0,
        rated_capacity_kw=2500.0,
        raw_residual_kw=residual_kw if active else 0.0,
        raw_irradiance_wm2=irrad,
        is_daylight_active=active,
        is_scale_degenerate=not active,
    )
    snap = AccumulatorSnapshot(
        count=40 if regime is StatsRegime.HEALTHY else 0,
        anchor_x=0.0,
        anchor_y=0.0,
        mean_dx=0.0,
        mean_dy=0.0,
        m2_x=std_kw * std_kw * 39.0,
        m2_y=1000.0,
        c_xy=0.0,
        min_x=-100.0,
        max_x=100.0,
        min_y=100.0,
        max_y=1000.0,
    )
    stats = ArrayStatsSummary(
        array_id="ARR-A01",
        valid_count=40 if regime is StatsRegime.HEALTHY else 0,
        night_zero_count=0,
        trip_count=0,
        missing_count=0,
        residual_mean_kw=0.0,
        residual_variance_kw2=std_kw * std_kw if regime is StatsRegime.HEALTHY else 0.0,
        residual_std_kw=std_kw if regime is StatsRegime.HEALTHY else 0.0,
        irradiance_mean_wm2=700.0,
        irradiance_std_wm2=80.0,
        covariance_res_irrad=0.0,
        correlation_res_irrad=0.0,
        regime=regime,
        snapshot=snap,
    )
    bias = BiasEstimate(
        event_id="ic-1",
        array_id="ARR-A01",
        string_id="STR-01",
        timestamp_sec=1700030000,
        sample_count=40,
        raw_residual_kw=residual_kw,
        causal_ewma_kw=-10.0,
        shrunk_bias_kw=-8.0,
        shrinkage_weight=0.77,
        prior_bias_kw=0.0,
        cloud_transient_damped=False,
        is_low_sample=False,
    )
    return frame, stats, bias


class TestIntervalCalib(unittest.TestCase):
    def test_logsumexp_and_sigmoid_extreme_magnitude_no_overflow(self) -> None:
        lse_hi = stable_logsumexp([10000.0, 9999.0])
        lse_lo = stable_logsumexp([-10000.0, -10001.0])
        self.assertTrue(math.isfinite(lse_hi))
        self.assertTrue(math.isfinite(lse_lo))
        self.assertAlmostEqual(lse_hi, 10000.0 + math.log1p(math.exp(-1.0)), places=10)
        self.assertEqual(stable_sigmoid(5000.0), 1.0)
        self.assertEqual(stable_sigmoid(-5000.0), 0.0)

    def test_log_normal_tail_extreme_z_no_underflow_nan(self) -> None:
        for z in (0.0, 2.0, 5.0, 20.0, 200.0, 5000.0):
            lp = stable_log_normal_tail(z)
            self.assertTrue(math.isfinite(lp))
            self.assertLessEqual(lp, 0.0)
        self.assertGreater(stable_log_normal_tail(5.0), stable_log_normal_tail(20.0))
        self.assertGreater(stable_log_normal_tail(20.0), stable_log_normal_tail(200.0))

    def test_extreme_cloud_edge_irradiance_spike_flagged_and_finite(self) -> None:
        cal = IntervalCalibrator(default_calibration_profile())
        frame, stats, bias = _mock_inputs(irrad=22000.0, csi=25.0, residual_kw=-1200.0, std_kw=35.0)
        iv = cal.calibrate(frame, stats, bias, forecast_kw=2200.0)
        self.assertTrue(iv.is_ood)
        self.assertEqual(iv.ood_flag, OodAnomalyFlag.CLOUD_EDGE_IRRADIANCE_SPIKE)
        self.assertTrue(math.isfinite(iv.exceedance_prob))
        self.assertTrue(0.0 <= iv.exceedance_prob <= 1.0)
        self.assertTrue(math.isfinite(iv.effective_std_kw))
        self.assertLessEqual(iv.lower_bound_kw, iv.upper_bound_kw)

    def test_extreme_residual_tail_ood_detection(self) -> None:
        cal = IntervalCalibrator(default_calibration_profile())
        frame, stats, bias = _mock_inputs(irrad=900.0, csi=1.05, residual_kw=-450.0, std_kw=40.0)
        iv = cal.calibrate(frame, stats, bias, forecast_kw=1800.0)
        self.assertTrue(iv.is_ood)
        self.assertEqual(iv.ood_flag, OodAnomalyFlag.EXTREME_RESIDUAL_TAIL)
        self.assertGreater(iv.exceedance_prob, 0.1)

    def test_night_inactive_interval_zeroed_and_marked_degenerate(self) -> None:
        cal = IntervalCalibrator(default_calibration_profile())
        frame, stats, bias = _mock_inputs(irrad=0.0, csi=0.0, residual_kw=0.0, std_kw=0.0, active=False)
        iv = cal.calibrate(frame, stats, bias, forecast_kw=0.0)
        self.assertFalse(iv.is_daylight_active)
        self.assertEqual(iv.ood_flag, OodAnomalyFlag.DEGENERATE_NIGHT_OR_FLAT)
        self.assertEqual(iv.exceedance_prob, 0.0)
        self.assertEqual(iv.lower_bound_kw, 0.0)
        self.assertEqual(iv.upper_bound_kw, 0.0)

    def test_zero_variance_daylight_uses_capacity_spread_floor_and_version_sync(self) -> None:
        prof = default_calibration_profile()
        cal = IntervalCalibrator(prof)
        frame, stats, bias = _mock_inputs(
            irrad=750.0,
            csi=1.0,
            residual_kw=0.0,
            std_kw=0.0,
            active=True,
            regime=StatsRegime.DEGENERATE_ZERO_VARIANCE,
        )
        iv1 = cal.calibrate(frame, stats, bias, forecast_kw=1500.0)
        self.assertGreater(iv1.effective_std_kw, 0.0)
        self.assertEqual(iv1.calibration_version, 1)

        prof_v3 = type(prof)(**{**prof.to_dict(), "version": 3})
        cal.sync_profile(prof_v3)
        iv3 = cal.calibrate(frame, stats, bias, forecast_kw=1500.0)
        self.assertEqual(iv3.calibration_version, 3)


if __name__ == "__main__":
    unittest.main()
