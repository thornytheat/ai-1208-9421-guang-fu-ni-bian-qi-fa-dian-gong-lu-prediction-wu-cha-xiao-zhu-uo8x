from __future__ import annotations

import math
import random
import statistics
import unittest

from pv_inverter_calib.irrad_stream import HarmonizedReading, TelemetryState
from pv_inverter_calib.residual_stats import (
    BivariateOnlineAccumulator,
    ResidualStatsEngine,
    StatsRegime,
)


def _reading(
    idx: int,
    residual_kw: float,
    irrad_wm2: float,
    state: TelemetryState = TelemetryState.VALID,
    array_id: str = "ARR-A01",
) -> HarmonizedReading:
    return HarmonizedReading(
        event_id=f"rs-{idx}",
        array_id=array_id,
        string_id=f"{array_id}-S01",
        timestamp_sec=1700000000 + idx * 60,
        solar_elevation_deg=-5.0 if state is TelemetryState.NIGHT_ZERO else 35.0,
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


class TestResidualStats(unittest.TestCase):
    def test_catastrophic_cancellation_immunity_under_huge_offset(self) -> None:
        base_offset = 1e9
        deltas_x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        deltas_y = [2.0, 4.0, 5.0, 4.0, 5.0, 7.0, 8.0, 9.0]
        acc = BivariateOnlineAccumulator()
        for dx, dy in zip(deltas_x, deltas_y):
            acc.update(base_offset + dx, base_offset + dy)

        expected_var_x = statistics.variance(deltas_x)
        expected_var_y = statistics.variance(deltas_y)
        self.assertAlmostEqual(acc.variance_x(ddof=1), expected_var_x, places=10)
        self.assertAlmostEqual(acc.variance_y(ddof=1), expected_var_y, places=10)
        self.assertAlmostEqual(acc.mean_x, base_offset + statistics.mean(deltas_x), places=6)

    def test_permutation_and_random_chunk_merge_invariance(self) -> None:
        rng = random.Random(9421)
        pairs = [(1e9 + rng.gauss(0.0, 12.5), 1e9 + rng.gauss(0.0, 20.0)) for _ in range(150)]
        whole = BivariateOnlineAccumulator()
        whole.update_many(pairs)

        shuffled = list(pairs)
        rng.shuffle(shuffled)
        shards = []
        pos = 0
        while pos < len(shuffled):
            width = rng.randint(1, 19)
            shard = BivariateOnlineAccumulator()
            shard.update_many(shuffled[pos : pos + width])
            shards.append(shard)
            pos += width

        merged = BivariateOnlineAccumulator.combine(shards)
        self.assertEqual(merged.count, whole.count)
        self.assertAlmostEqual(merged.mean_x, whole.mean_x, places=7)
        self.assertAlmostEqual(merged.variance_x(), whole.variance_x(), places=8)
        self.assertAlmostEqual(merged.variance_y(), whole.variance_y(), places=8)
        self.assertAlmostEqual(merged.covariance(), whole.covariance(), places=8)
        self.assertAlmostEqual(merged.correlation(), whole.correlation(), places=10)

    def test_night_zero_variance_no_division_by_zero(self) -> None:
        acc = BivariateOnlineAccumulator()
        for _ in range(40):
            acc.update(0.0, 0.0)
        self.assertEqual(acc.regime_x(), StatsRegime.DEGENERATE_ZERO_VARIANCE)
        self.assertEqual(acc.variance_x(), 0.0)
        self.assertEqual(acc.correlation(), 0.0)
        z_eval = acc.evaluate_zscore_x(25.0)
        self.assertFalse(z_eval.is_valid)
        self.assertEqual(z_eval.z_score, 0.0)
        self.assertEqual(z_eval.regime, StatsRegime.DEGENERATE_ZERO_VARIANCE)

    def test_non_valid_states_excluded_from_daytime_residual_variance(self) -> None:
        engine = ResidualStatsEngine()
        day_vals = [-20.0, 15.0, -10.0, 25.0, -5.0, 12.0]
        for i, val in enumerate(day_vals):
            engine.observe(_reading(i, val, 700.0 + i * 10.0, TelemetryState.VALID))
        before = engine.summarize("ARR-A01")

        for j in range(30):
            engine.observe(_reading(100 + j, 0.0, 0.0, TelemetryState.NIGHT_ZERO))
        engine.observe(_reading(200, 0.0, 800.0, TelemetryState.INVERTER_TRIP))
        engine.observe(_reading(201, 0.0, 0.0, TelemetryState.MISSING))

        after = engine.summarize("ARR-A01")
        self.assertEqual(after.valid_count, len(day_vals))
        self.assertEqual(after.night_zero_count, 30)
        self.assertEqual(after.trip_count, 1)
        self.assertEqual(after.missing_count, 1)
        self.assertAlmostEqual(after.residual_variance_kw2, before.residual_variance_kw2, places=12)

    def test_correlation_bounded_and_finite_on_collinear_series(self) -> None:
        acc = BivariateOnlineAccumulator()
        for i in range(1, 25):
            acc.update(float(i) * 3.0, float(i) * 6.0 + 100.0)
        corr = acc.correlation()
        self.assertTrue(math.isfinite(corr))
        self.assertAlmostEqual(corr, 1.0, places=10)

    def test_insufficient_samples_regime_and_non_finite_rejected(self) -> None:
        acc = BivariateOnlineAccumulator()
        acc.update(10.0, 500.0)
        self.assertEqual(acc.regime_x(), StatsRegime.INSUFFICIENT_SAMPLES)
        with self.assertRaises(ValueError):
            acc.update(math.nan, 500.0)


if __name__ == "__main__":
    unittest.main()
