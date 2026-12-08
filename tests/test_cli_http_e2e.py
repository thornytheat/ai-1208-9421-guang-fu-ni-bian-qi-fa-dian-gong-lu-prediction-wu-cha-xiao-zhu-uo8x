from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib import error as url_error
from urllib import request as url_request
from contextlib import redirect_stdout

from pv_inverter_calib.cli import main as cli_main
from pv_inverter_calib.engine import SolarCalibrationEngine
from pv_inverter_calib.irrad_stream import RawTelemetry
from pv_inverter_calib.server import create_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = url_request.Request(url, data=data, headers=headers, method=method)
    try:
        with url_request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except url_error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestCliHttpE2E(unittest.TestCase):
    def test_cli_demo_outputs_valid_json_with_rollback_audit(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["health"]["status"], "ok")
        self.assertEqual(data["rollback_v3"]["active_profile"]["version"], 3)
        self.assertGreaterEqual(data["invalidated_command_count"], 1)

    def test_cli_bench_reports_throughput_latency_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "200"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"], 200)
        self.assertGreater(data["throughput_per_sec"], 0.0)
        self.assertGreater(data["peak_memory_bytes"], 0)
        self.assertTrue(data["bounded_memory_ok"])

    def test_cli_fuzz_passes_all_numerical_and_statistical_invariants(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fuzz", "--seed", "42"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_invariants_passed"])
        self.assertTrue(data["affine_invariance"]["passed"])
        self.assertTrue(data["permutation_chunk_merge"]["passed"])
        self.assertTrue(data["extreme_irradiance"]["finite_ok"])

    def test_cross_module_version_propagation_and_rollback_in_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = SolarCalibrationEngine(data_dir=Path(tmp))
            try:
                engine.ingest_telemetry(
                    [
                        RawTelemetry(
                            event_id="e-prop-1",
                            array_id="ARR-P01",
                            string_id="STR-P01",
                            timestamp_sec=1700080000,
                            solar_elevation_deg=36.0,
                            irradiance=810.0,
                            irradiance_unit="W/m^2",
                            forecast_power=1900.0,
                            actual_power=1860.0,
                            power_unit="kW",
                            grid_freq_hz=50.01,
                        )
                    ]
                )
                engine.publish_calibration(expected_version=1, updates={"reserve_margin_kw": 90.0})
                health = engine.health_status()
                self.assertEqual(health["active_calibration_version"], 2)
                self.assertEqual(health["module_versions"]["plant_normalizer"], 2)
                self.assertEqual(health["module_versions"]["sky_drift"], 2)
                self.assertEqual(health["module_versions"]["interval_calib"], 2)
                self.assertEqual(health["module_versions"]["curtail_arbiter"], 2)

                engine.rollback_calibration(target_version=1, expected_version=2)
                health_rb = engine.health_status()
                self.assertEqual(health_rb["active_calibration_version"], 3)
                self.assertTrue(all(v == 3 for v in health_rb["module_versions"].values()))
            finally:
                engine.close()

    def test_http_server_health_routes_telemetry_intervals_and_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = SolarCalibrationEngine(data_dir=Path(tmp))
            server = create_server(host="127.0.0.1", port=0, engine=engine)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st, health = _http_json(f"{base}/healthz")
                self.assertEqual(st, 200)
                self.assertEqual(health["status"], "ok")

                st, routes = _http_json(f"{base}/routes")
                self.assertEqual(st, 200)
                self.assertGreaterEqual(len(routes["routes"]), 6)

                st, ingest = _http_json(
                    f"{base}/api/v1/arrays/ARR-HTTP/telemetry",
                    method="POST",
                    payload={
                        "records": [
                            {
                                "event_id": "http-1",
                                "string_id": "STR-H1",
                                "timestamp_sec": 1700090000,
                                "solar_elevation_deg": 40.0,
                                "irradiance": 0.95,
                                "irradiance_unit": "kW/m^2",
                                "forecast_power": 2.1,
                                "actual_power": 2.02,
                                "power_unit": "MW",
                                "inverter_status": "ONLINE",
                                "grid_freq_hz": 50.02,
                            },
                            {
                                "event_id": "http-2",
                                "string_id": "STR-H1",
                                "timestamp_sec": 1700090060,
                                "solar_elevation_deg": 41.0,
                                "irradiance": 1680.0,
                                "irradiance_unit": "W/m^2",
                                "forecast_power": 2200.0,
                                "actual_power": 1950.0,
                                "power_unit": "kW",
                                "inverter_status": "ONLINE",
                                "grid_freq_hz": 50.11,
                            },
                        ]
                    },
                )
                self.assertEqual(st, 200)
                self.assertEqual(ingest["processed_count"], 2)
                self.assertTrue(ingest["latest_interval"]["is_ood"])

                st, iv = _http_json(f"{base}/api/v1/arrays/ARR-HTTP/intervals")
                self.assertEqual(st, 200)
                self.assertEqual(iv["interval"]["array_id"], "ARR-HTTP")

                st, dr = _http_json(f"{base}/api/v1/arrays/ARR-HTTP/drift")
                self.assertEqual(st, 200)
                self.assertEqual(dr["drift"]["array_id"], "ARR-HTTP")
            finally:
                server.shutdown()
                server.server_close()
                engine.close()
                thread.join(timeout=2)

    def test_http_calibrations_publish_conflict_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = SolarCalibrationEngine(data_dir=Path(tmp))
            server = create_server(host="127.0.0.1", port=0, engine=engine)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st, pub = _http_json(
                    f"{base}/api/v1/calibrations",
                    method="POST",
                    payload={
                        "action": "publish",
                        "expected_version": 1,
                        "updates": {"reserve_margin_kw": 100.0},
                        "actor": "api_test",
                    },
                )
                self.assertEqual(st, 200)
                self.assertEqual(pub["active_profile"]["version"], 2)

                st_conflict, err = _http_json(
                    f"{base}/api/v1/calibrations",
                    method="POST",
                    payload={
                        "action": "publish",
                        "expected_version": 1,
                        "updates": {"reserve_margin_kw": 85.0},
                    },
                )
                self.assertEqual(st_conflict, 409)
                self.assertEqual(err["error"], "VERSION_CONFLICT")

                st_rb, rb = _http_json(
                    f"{base}/api/v1/calibrations",
                    method="POST",
                    payload={
                        "action": "rollback",
                        "expected_version": 2,
                        "target_version": 1,
                        "actor": "api_test",
                    },
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(rb["active_profile"]["version"], 3)
                self.assertEqual(rb["active_profile"]["rolled_back_from"], 1)
            finally:
                server.shutdown()
                server.server_close()
                engine.close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
