from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib import error as url_error
from urllib import request as url_request

from pv_inverter_calib.engine import SolarCalibrationEngine
from pv_inverter_calib.irrad_stream import RawTelemetry
from pv_inverter_calib.server import create_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = url_request.Request(url, data=data, headers=headers, method=method)
    try:
        with url_request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except url_error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _telemetry(event_id: str, idx: int, residual_kw: float, irrad: float = 800.0) -> RawTelemetry:
    return RawTelemetry(
        event_id=event_id,
        array_id="ARR-RT",
        string_id="STR-RT1",
        timestamp_sec=1700400000 + idx * 60,
        solar_elevation_deg=38.0,
        irradiance=irrad,
        irradiance_unit="W/m^2",
        forecast_power=1800.0,
        actual_power=1800.0 + residual_kw,
        power_unit="kW",
        inverter_status="ONLINE",
        grid_freq_hz=50.01,
    )


class TestEngineRetraction(unittest.TestCase):
    def test_engine_retraction_matches_replay_of_survivors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = SolarCalibrationEngine(data_dir=Path(tmp))
            try:
                records = [_telemetry(f"rt-{i}", i, float((i % 6) - 3)) for i in range(60)]
                engine.ingest_telemetry(records)

                withdrawn = [f"rt-{i}" for i in (20, 35, 48)]
                result = engine.retract_drift_observations("ARR-RT", withdrawn)
                self.assertEqual(result["active_calibration_version"], 1)
                self.assertEqual(
                    set(result["removed_daylight_event_ids"]), set(withdrawn)
                )

                # Reference engine replaying only the surviving valid inputs.
                ref_engine = SolarCalibrationEngine(data_dir=Path(tmp) / "ref")
                try:
                    survivors = [r for r in records if r.event_id not in set(withdrawn)]
                    ref_engine.ingest_telemetry(survivors)
                    ref_report = ref_engine.get_array_drift("ARR-RT")["drift"]
                finally:
                    ref_engine.close()

                post_report = result["report"]
                for field in (
                    "status",
                    "baseline_daylight_count",
                    "active_daylight_count",
                    "irradiance_js_norm",
                    "residual_js_norm",
                    "residual_psi",
                    "residual_median_shift_kw",
                    "composite_drift_score",
                    "is_alert",
                ):
                    self.assertEqual(post_report[field], ref_report[field], field)
                # retracted_daylight_count is an audit counter, not window content;
                # the reference replay never performed a withdrawal.
                self.assertEqual(post_report["retracted_daylight_count"], len(withdrawn))
                self.assertEqual(ref_report["retracted_daylight_count"], 0)
            finally:
                engine.close()

    def test_engine_unknown_event_id_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = SolarCalibrationEngine(data_dir=Path(tmp))
            try:
                engine.ingest_telemetry([_telemetry("rt-0", 0, 1.0)])
                result = engine.retract_drift_observations("ARR-RT", ["ghost"])
                self.assertEqual(result["unknown_event_ids"], ["ghost"])
                self.assertEqual(result["removed_daylight_event_ids"], [])
            finally:
                engine.close()


class TestHttpRetraction(unittest.TestCase):
    def test_http_retraction_endpoint_rebuilds_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = SolarCalibrationEngine(data_dir=Path(tmp))
            server = create_server(host="127.0.0.1", port=0, engine=engine)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                records = [_telemetry(f"http-rt-{i}", i, float((i % 5) - 2)) for i in range(40)]
                st, _ = _http_json(
                    f"{base}/api/v1/arrays/ARR-RT/telemetry",
                    method="POST",
                    payload={"records": [
                        {
                            "event_id": r.event_id,
                            "string_id": r.string_id,
                            "timestamp_sec": r.timestamp_sec,
                            "solar_elevation_deg": r.solar_elevation_deg,
                            "irradiance": r.irradiance,
                            "irradiance_unit": r.irradiance_unit,
                            "forecast_power": r.forecast_power,
                            "actual_power": r.actual_power,
                            "power_unit": r.power_unit,
                            "inverter_status": r.inverter_status,
                            "grid_freq_hz": r.grid_freq_hz,
                        }
                        for r in records
                    ]},
                )
                self.assertEqual(st, 200)

                st, before = _http_json(f"{base}/api/v1/arrays/ARR-RT/drift")
                self.assertEqual(st, 200)

                st, retraction = _http_json(
                    f"{base}/api/v1/arrays/ARR-RT/drift/retractions",
                    method="POST",
                    payload={"event_ids": ["http-rt-10", "http-rt-11"]},
                )
                self.assertEqual(st, 200)
                self.assertEqual(
                    retraction["removed_daylight_event_ids"],
                    ["http-rt-10", "http-rt-11"],
                )
                self.assertEqual(retraction["report"]["retracted_daylight_count"], 2)

                st, bad = _http_json(
                    f"{base}/api/v1/arrays/ARR-RT/drift/retractions",
                    method="POST",
                    payload={"event_ids": []},
                )
                self.assertEqual(st, 400)
                self.assertEqual(bad["error"], "BAD_REQUEST")

                st, after = _http_json(f"{base}/api/v1/arrays/ARR-RT/drift")
                self.assertEqual(st, 200)
                self.assertEqual(after["drift"]["retracted_daylight_count"], 2)
            finally:
                server.shutdown()
                server.server_close()
                engine.close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
