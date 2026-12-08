from __future__ import annotations

import random
import unittest

from pv_inverter_calib.irrad_stream import IrradianceStreamIntake, RawTelemetry
from pv_inverter_calib.plant_normalizer import (
    ElevationBand,
    PlantNormalizer,
    classify_elevation_band,
    clear_sky_envelope_wm2,
)
from pv_inverter_calib.solar_ledger import default_calibration_profile


class TestPlantNormalizer(unittest.TestCase):
    def test_affine_scale_and_translation_invariance(self) -> None:
        rng = random.Random(77)
        xs = [rng.gauss(15.0, 6.2) for _ in range(60)]
        ys = [4.5 * x + 250_000.0 for x in xs]
        z_x, _, _ = PlantNormalizer.standardize_affine_invariant(xs)
        z_y, _, _ = PlantNormalizer.standardize_affine_invariant(ys)
        for a, b in zip(z_x, z_y):
            self.assertAlmostEqual(a, b, places=9)

    def test_unit_conversion_yields_identical_normalized_frames(self) -> None:
        prof = default_calibration_profile()
        norm_kw = PlantNormalizer(prof)
        norm_mw = PlantNormalizer(prof)
        in_kw = IrradianceStreamIntake()
        in_mw = IrradianceStreamIntake()

        for i in range(10):
            ts = 1700010000 + i * 60
            irrad = 600.0 + i * 25.0
            fc = 1400.0 + i * 30.0
            act = fc + (-35.0 + i * 6.0)
            in_kw.ingest(
                [
                    RawTelemetry(
                        event_id=f"kw-{i}",
                        array_id="ARR-A01",
                        string_id="S1",
                        timestamp_sec=ts,
                        solar_elevation_deg=35.0,
                        irradiance=irrad,
                        irradiance_unit="W/m^2",
                        forecast_power=fc,
                        actual_power=act,
                        power_unit="kW",
                        rated_capacity_kw=2500.0,
                    )
                ],
                flush_ready=False,
            )
            in_mw.ingest(
                [
                    RawTelemetry(
                        event_id=f"mw-{i}",
                        array_id="ARR-A01",
                        string_id="S1",
                        timestamp_sec=ts,
                        solar_elevation_deg=35.0,
                        irradiance=irrad / 1000.0,
                        irradiance_unit="kW/m^2",
                        forecast_power=fc / 1000.0,
                        actual_power=act / 1000.0,
                        power_unit="MW",
                        rated_capacity_kw=2500.0,
                    )
                ],
                flush_ready=False,
            )

        frames_kw = norm_kw.fit_transform_batch(in_kw.flush_all())
        frames_mw = norm_mw.fit_transform_batch(in_mw.flush_all())
        for fk, fm in zip(frames_kw, frames_mw):
            self.assertAlmostEqual(fk.capacity_pu_residual, fm.capacity_pu_residual, places=10)
            self.assertAlmostEqual(fk.standardized_residual, fm.standardized_residual, places=10)
            self.assertAlmostEqual(fk.clear_sky_index, fm.clear_sky_index, places=10)

    def test_cross_array_scale_isolation(self) -> None:
        prof = default_calibration_profile()
        normalizer = PlantNormalizer(prof)
        intake = IrradianceStreamIntake()

        for i in range(8):
            intake.ingest(
                [
                    RawTelemetry(
                        event_id=f"a1-{i}",
                        array_id="ARR-SMALL",
                        string_id="S1",
                        timestamp_sec=1000 + i * 60,
                        solar_elevation_deg=30.0,
                        irradiance=700.0 + i * 10.0,
                        irradiance_unit="W/m^2",
                        forecast_power=1000.0,
                        actual_power=1000.0 + (i - 3) * 5.0,
                        power_unit="kW",
                        rated_capacity_kw=1000.0,
                    ),
                    RawTelemetry(
                        event_id=f"a2-{i}",
                        array_id="ARR-LARGE",
                        string_id="S1",
                        timestamp_sec=1000 + i * 60,
                        solar_elevation_deg=30.0,
                        irradiance=700.0 + i * 10.0,
                        irradiance_unit="W/m^2",
                        forecast_power=10000.0,
                        actual_power=10000.0 + (i - 3) * 500.0,
                        power_unit="kW",
                        rated_capacity_kw=10000.0,
                    ),
                ],
                flush_ready=False,
            )
        normalizer.fit_transform_batch(intake.flush_all())
        p_small = normalizer.get_scale_parameters("ARR-SMALL", ElevationBand.MID_SUN)
        p_large = normalizer.get_scale_parameters("ARR-LARGE", ElevationBand.MID_SUN)
        self.assertLess(p_small.residual_scale_kw, 25.0)
        self.assertGreater(p_large.residual_scale_kw, 1000.0)

    def test_night_and_constant_series_degenerate_scale_safe(self) -> None:
        z, center, scale = PlantNormalizer.standardize_affine_invariant([5.0, 5.0, 5.0, 5.0])
        self.assertEqual(z, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(center, 5.0)
        self.assertEqual(scale, 0.0)
        self.assertEqual(clear_sky_envelope_wm2(-12.0, 1000.0), 0.0)
        self.assertEqual(classify_elevation_band(-0.1), ElevationBand.NIGHT)

    def test_elevation_bands_partition_diurnal_arc(self) -> None:
        self.assertEqual(classify_elevation_band(-3.0), ElevationBand.NIGHT)
        self.assertEqual(classify_elevation_band(10.0), ElevationBand.LOW_SUN)
        self.assertEqual(classify_elevation_band(35.0), ElevationBand.MID_SUN)
        self.assertEqual(classify_elevation_band(65.0), ElevationBand.HIGH_SUN)

    def test_calibration_version_propagation_on_sync(self) -> None:
        prof1 = default_calibration_profile()
        normalizer = PlantNormalizer(prof1)
        self.assertEqual(normalizer.calibration_version, 1)

        prof2 = default_calibration_profile()
        prof2_v2 = type(prof2)(**{**prof2.to_dict(), "version": 2})
        normalizer.sync_profile(prof2_v2)
        self.assertEqual(normalizer.calibration_version, 2)
        params = normalizer.get_scale_parameters("ARR-NEW", ElevationBand.MID_SUN)
        self.assertEqual(params.calibration_version, 2)


if __name__ == "__main__":
    unittest.main()
