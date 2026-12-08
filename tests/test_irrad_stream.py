from __future__ import annotations

import math
import unittest

from pv_inverter_calib.irrad_stream import (
    IrradianceStreamIntake,
    RawTelemetry,
    StreamBufferConfig,
    StreamErrorCode,
    TelemetryState,
)


def _raw(
    event_id: str,
    ts: int,
    irrad: float | None = 650.0,
    irrad_unit: str = "W/m^2",
    fc: float | None = 1600.0,
    act: float | None = 1560.0,
    pwr_unit: str = "kW",
    elev: float | None = 30.0,
    status: str = "ONLINE",
    array_id: str = "ARR-A01",
) -> RawTelemetry:
    return RawTelemetry(
        event_id=event_id,
        array_id=array_id,
        string_id=f"{array_id}-S01",
        timestamp_sec=ts,
        solar_elevation_deg=elev,
        irradiance=irrad,
        irradiance_unit=irrad_unit,
        forecast_power=fc,
        actual_power=act,
        power_unit=pwr_unit,
        inverter_status=status,
        grid_freq_hz=50.0,
        rated_capacity_kw=2500.0,
    )


class TestIrradStream(unittest.TestCase):
    def test_unit_harmonization_wm2_kwm2_kw_mw(self) -> None:
        intake = IrradianceStreamIntake()
        intake.ingest(
            [
                _raw("e-wm2", 1000, irrad=820.0, irrad_unit="W/m^2", fc=1500.0, act=1450.0, pwr_unit="kW"),
                _raw("e-kwm2", 1060, irrad=0.82, irrad_unit="kW/m^2", fc=1.50, act=1.45, pwr_unit="MW"),
            ],
            flush_ready=False,
        )
        readings = intake.flush_array("ARR-A01")
        self.assertEqual(len(readings), 2)
        self.assertAlmostEqual(readings[0].irradiance_wm2, readings[1].irradiance_wm2, places=9)
        self.assertAlmostEqual(readings[0].forecast_kw, readings[1].forecast_kw, places=9)
        self.assertAlmostEqual(readings[0].actual_kw, readings[1].actual_kw, places=9)
        self.assertAlmostEqual(readings[0].residual_kw, readings[1].residual_kw, places=9)

    def test_tri_state_missingness_night_zero_vs_trip_vs_missing(self) -> None:
        intake = IrradianceStreamIntake()
        intake.ingest(
            [
                _raw("e-night", 1000, irrad=0.0, fc=0.0, act=0.0, elev=-7.0, status="NIGHT_STANDBY"),
                _raw("e-trip", 1060, irrad=780.0, fc=1800.0, act=0.0, elev=32.0, status="TRIPPED"),
                _raw("e-miss", 1120, irrad=None, fc=1800.0, act=1750.0, elev=33.0, status="ONLINE"),
                _raw("e-nan", 1180, irrad=math.nan, fc=1800.0, act=1750.0, elev=34.0, status="ONLINE"),
                _raw("e-ok", 1240, irrad=790.0, fc=1800.0, act=1760.0, elev=35.0, status="ONLINE"),
            ],
            flush_ready=False,
        )
        out = {r.event_id: r.state for r in intake.flush_array("ARR-A01")}
        self.assertEqual(out["e-night"], TelemetryState.NIGHT_ZERO)
        self.assertEqual(out["e-trip"], TelemetryState.INVERTER_TRIP)
        self.assertEqual(out["e-miss"], TelemetryState.MISSING)
        self.assertEqual(out["e-nan"], TelemetryState.MISSING)
        self.assertEqual(out["e-ok"], TelemetryState.VALID)

    def test_out_of_order_late_arrival_reordering_and_watermark_quarantine(self) -> None:
        intake = IrradianceStreamIntake(StreamBufferConfig(max_watermark_lag_sec=120))
        res1 = intake.ingest(
            [
                _raw("e-1000", 1000),
                _raw("e-1100", 1100),
                _raw("e-1040-late", 1040),
            ],
            flush_ready=False,
        )
        self.assertEqual(len(res1.quarantined), 0)
        # Watermark is now 1100 - 120 = 980; an event at 900 must be quarantined
        res2 = intake.ingest([_raw("e-too-late", 900)], flush_ready=False)
        self.assertEqual(len(res2.quarantined), 1)
        self.assertEqual(res2.quarantined[0].error_code, StreamErrorCode.OUT_OF_WATERMARK)

        ordered = intake.flush_array("ARR-A01")
        self.assertEqual([r.timestamp_sec for r in ordered], [1000, 1040, 1100])
        self.assertEqual(ordered[1].late_arrival_sec, 60)

    def test_duplicate_event_id_deduplication(self) -> None:
        intake = IrradianceStreamIntake()
        r1 = intake.ingest([_raw("dup-01", 2000), _raw("dup-01", 2000)], flush_ready=False)
        self.assertEqual(len(r1.quarantined), 1)
        self.assertEqual(r1.quarantined[0].error_code, StreamErrorCode.DUPLICATE_EVENT)
        self.assertEqual(len(intake.flush_array("ARR-A01")), 1)

    def test_invalid_unit_quarantined_without_crash(self) -> None:
        intake = IrradianceStreamIntake()
        res = intake.ingest(
            [_raw("bad-unit", 2000, irrad_unit="BTU/ft2"), _raw("bad-pwr", 2060, pwr_unit="GW")],
            flush_ready=False,
        )
        self.assertEqual(len(res.quarantined), 2)
        self.assertTrue(all(q.error_code is StreamErrorCode.INVALID_UNIT for q in res.quarantined))

    def test_bounded_buffer_evicts_oldest_deterministically(self) -> None:
        intake = IrradianceStreamIntake(StreamBufferConfig(max_watermark_lag_sec=600, max_buffer_entries=3))
        res = intake.ingest(
            [_raw(f"b-{i}", 1000 + i * 10) for i in range(5)],
            flush_ready=False,
        )
        self.assertEqual(res.evicted_count, 2)
        self.assertEqual(res.buffered_count, 3)
        self.assertTrue(all(q.error_code is StreamErrorCode.BUFFER_OVERFLOW for q in res.quarantined))
        remaining = intake.flush_array("ARR-A01")
        self.assertEqual([r.timestamp_sec for r in remaining], [1020, 1030, 1040])


if __name__ == "__main__":
    unittest.main()
