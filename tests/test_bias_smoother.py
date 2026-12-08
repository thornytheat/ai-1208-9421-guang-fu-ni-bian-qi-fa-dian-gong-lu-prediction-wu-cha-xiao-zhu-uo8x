from __future__ import annotations

import unittest

from pv_inverter_calib.bias_smoother import (
    BiasSmootherConfig,
    CausalBiasSmoother,
    CausalOrderError,
    SmootherErrorCode,
)
from pv_inverter_calib.plant_normalizer import ElevationBand, NormalizedTelemetryFrame


def _frame(
    idx: int,
    ts: int,
    residual_kw: float,
    string_id: str = "STR-01",
    csi: float = 1.0,
    active: bool = True,
) -> NormalizedTelemetryFrame:
    return NormalizedTelemetryFrame(
        event_id=f"bf-{idx}",
        array_id="ARR-A01",
        string_id=string_id,
        timestamp_sec=ts,
        calibration_version=1,
        elevation_band=ElevationBand.MID_SUN if active else ElevationBand.NIGHT,
        capacity_pu_residual=residual_kw / 2500.0,
        standardized_residual=residual_kw / 50.0,
        clear_sky_index=csi,
        irradiance_zscore=0.0,
        rated_capacity_kw=2500.0,
        raw_residual_kw=residual_kw if active else 0.0,
        raw_irradiance_wm2=750.0 if active else 0.0,
        is_daylight_active=active,
        is_scale_degenerate=not active,
    )


class TestBiasSmoother(unittest.TestCase):
    def test_strict_causal_prefix_invariance_no_future_leakage(self) -> None:
        prefix = [_frame(i, 1000 + i * 60, -20.0 + i * 3.0) for i in range(10)]
        future_a = [_frame(10 + j, 1600 + j * 60, 5.0) for j in range(5)]
        future_b = [_frame(10 + j, 1600 + j * 60, 950.0) for j in range(5)]

        sm_a = CausalBiasSmoother(BiasSmootherConfig(prior_bias_kw=0.0, shrinkage_pseudo_count=10.0))
        sm_b = CausalBiasSmoother(BiasSmootherConfig(prior_bias_kw=0.0, shrinkage_pseudo_count=10.0))

        out_a = sm_a.smooth_causal_series(prefix + future_a)
        out_b = sm_b.smooth_causal_series(prefix + future_b)

        for idx in range(len(prefix)):
            self.assertAlmostEqual(out_a[idx].shrunk_bias_kw, out_b[idx].shrunk_bias_kw, places=12)
            self.assertAlmostEqual(out_a[idx].causal_ewma_kw, out_b[idx].causal_ewma_kw, places=12)

    def test_non_causal_backwards_timestamp_raises_error(self) -> None:
        sm = CausalBiasSmoother()
        sm.observe_frame(_frame(1, 2000, -15.0))
        with self.assertRaises(CausalOrderError) as ctx:
            sm.observe_frame(_frame(2, 1940, -12.0))
        self.assertEqual(ctx.exception.code, SmootherErrorCode.NON_CAUSAL_TIMESTAMP)

    def test_low_sample_new_string_shrinks_toward_prior(self) -> None:
        sm = CausalBiasSmoother(
            BiasSmootherConfig(prior_bias_kw=-10.0, shrinkage_pseudo_count=15.0, ewma_alpha=0.5)
        )
        est = sm.observe_frame(_frame(1, 1000, 400.0, string_id="STR-NEW"))
        self.assertTrue(est.is_low_sample)
        self.assertLess(est.shrinkage_weight, 0.1)
        self.assertLess(abs(est.shrunk_bias_kw - (-10.0)), 25.0)

    def test_mature_string_converges_to_true_bias(self) -> None:
        sm = CausalBiasSmoother(
            BiasSmootherConfig(prior_bias_kw=0.0, shrinkage_pseudo_count=8.0, ewma_alpha=0.3)
        )
        est = None
        for i in range(80):
            est = sm.observe_frame(_frame(i, 1000 + i * 60, -60.0, string_id="STR-MATURE"))
        assert est is not None
        self.assertFalse(est.is_low_sample)
        self.assertGreater(est.shrinkage_weight, 0.85)
        self.assertAlmostEqual(est.shrunk_bias_kw, -60.0, delta=6.0)

    def test_cloud_transient_spike_damps_effective_alpha(self) -> None:
        sm_norm = CausalBiasSmoother(BiasSmootherConfig(ewma_alpha=0.4, shrinkage_pseudo_count=2.0))
        sm_cloud = CausalBiasSmoother(BiasSmootherConfig(ewma_alpha=0.4, shrinkage_pseudo_count=2.0))
        for i in range(10):
            sm_norm.observe_frame(_frame(i, 1000 + i * 60, 0.0, csi=1.0))
            sm_cloud.observe_frame(_frame(i, 1000 + i * 60, 0.0, csi=1.0))
        est_norm = sm_norm.observe_frame(_frame(11, 2000, 300.0, csi=1.0))
        est_cloud = sm_cloud.observe_frame(_frame(11, 2000, 300.0, csi=1.55))
        self.assertFalse(est_norm.cloud_transient_damped)
        self.assertTrue(est_cloud.cloud_transient_damped)
        self.assertLess(abs(est_cloud.shrunk_bias_kw), abs(est_norm.shrunk_bias_kw))

    def test_night_inactive_frames_preserve_string_sample_count(self) -> None:
        sm = CausalBiasSmoother()
        sm.observe_frame(_frame(1, 1000, -30.0, active=True))
        est_night = sm.observe_frame(_frame(2, 1060, 0.0, active=False))
        self.assertEqual(est_night.sample_count, 1)
        st = sm.get_string_state("ARR-A01", "STR-01")
        assert st is not None
        self.assertEqual(st.sample_count, 1)


if __name__ == "__main__":
    unittest.main()
