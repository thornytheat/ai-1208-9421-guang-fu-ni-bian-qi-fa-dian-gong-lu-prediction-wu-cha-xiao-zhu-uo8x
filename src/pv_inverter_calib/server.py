from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from typing import Any
from urllib.parse import urlparse

from .curtail_arbiter import StaleVersionError
from .engine import SolarCalibrationEngine
from .irrad_stream import RawTelemetry
from .solar_ledger import LedgerError, LedgerErrorCode

_TELEMETRY_RE = re.compile(r"^/api/v1/arrays/([^/]+)/telemetry$")
_INTERVALS_RE = re.compile(r"^/api/v1/arrays/([^/]+)/intervals$")
_DRIFT_RE = re.compile(r"^/api/v1/arrays/([^/]+)/drift$")
_RETRACT_RE = re.compile(r"^/api/v1/arrays/([^/]+)/drift/retractions$")

REGISTERED_ROUTES = [
    {"method": "GET", "path": "/healthz", "summary": "Service health and active calibration version"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {
        "method": "POST",
        "path": "/api/v1/arrays/<id>/telemetry",
        "summary": "Ingest inverter/pyranometer telemetry and compute curtailment decision",
    },
    {
        "method": "GET",
        "path": "/api/v1/arrays/<id>/intervals",
        "summary": "Retrieve calibrated power error interval and exceedance probability",
    },
    {
        "method": "GET",
        "path": "/api/v1/arrays/<id>/drift",
        "summary": "Retrieve daylight sliding-window irradiance and residual drift report",
    },
    {
        "method": "POST",
        "path": "/api/v1/arrays/<id>/drift/retractions",
        "summary": "Withdraw inaccurate observations and rebuild drift windows by replay",
    },
    {
        "method": "POST",
        "path": "/api/v1/calibrations",
        "summary": "Publish a new calibration version or roll back an earlier version",
    },
]


class SolarCalibrationHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: SolarCalibrationEngine,
    ) -> None:
        self.engine = engine
        super().__init__(server_address, SolarCalibrationRequestHandler)


class SolarCalibrationRequestHandler(BaseHTTPRequestHandler):
    server: SolarCalibrationHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/healthz":
            self._send_json(HTTPStatus.OK, self.server.engine.health_status())
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": REGISTERED_ROUTES})
            return

        m_int = _INTERVALS_RE.match(path)
        if m_int:
            array_id = m_int.group(1)
            payload = self.server.engine.get_array_interval(array_id)
            if payload is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "ARRAY_NOT_FOUND", "detail": f"No telemetry calibrated for {array_id}"},
                )
                return
            self._send_json(HTTPStatus.OK, payload)
            return

        m_drift = _DRIFT_RE.match(path)
        if m_drift:
            array_id = m_drift.group(1)
            self._send_json(HTTPStatus.OK, self.server.engine.get_array_drift(array_id))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        m_tel = _TELEMETRY_RE.match(path)
        if m_tel:
            array_id = m_tel.group(1)
            try:
                body = self._read_json_body()
                raw_items = body.get("records") if "records" in body else [body]
                if not isinstance(raw_items, list) or not raw_items:
                    raise ValueError("records must be a non-empty list or telemetry object")
                records = [RawTelemetry.from_mapping(item, default_array_id=array_id) for item in raw_items]
                flush_all = bool(body.get("flush_all", True))
                result = self.server.engine.ingest_telemetry(records, flush_all=flush_all)
                self._send_json(HTTPStatus.OK, result)
            except StaleVersionError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error": exc.code.value, "detail": str(exc)},
                )
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "BAD_REQUEST", "detail": str(exc)},
                )
            return

        m_retract = _RETRACT_RE.match(path)
        if m_retract:
            array_id = m_retract.group(1)
            try:
                body = self._read_json_body()
                raw_ids = body.get("event_ids")
                if not isinstance(raw_ids, list) or not raw_ids:
                    raise ValueError("event_ids must be a non-empty list")
                event_ids = [str(eid) for eid in raw_ids]
                result = self.server.engine.retract_drift_observations(array_id, event_ids)
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "BAD_REQUEST", "detail": str(exc)},
                )
            return

        if path == "/api/v1/calibrations":
            try:
                body = self._read_json_body()
                action = str(body.get("action", "publish")).lower()
                expected_version = int(body["expected_version"])
                actor = str(body.get("actor", "http_operator"))
                reason = str(body.get("reason", "API calibration update"))
                if action == "rollback":
                    target_version = int(body["target_version"])
                    res = self.server.engine.rollback_calibration(
                        target_version=target_version,
                        expected_version=expected_version,
                        actor=actor,
                        reason=reason,
                    )
                else:
                    updates = body.get("updates", {})
                    if not isinstance(updates, dict):
                        raise ValueError("updates must be a JSON object")
                    res = self.server.engine.publish_calibration(
                        expected_version=expected_version,
                        updates=updates,
                        actor=actor,
                        reason=reason,
                    )
                self._send_json(HTTPStatus.OK, res.to_dict())
            except LedgerError as exc:
                status = (
                    HTTPStatus.CONFLICT
                    if exc.code is LedgerErrorCode.VERSION_CONFLICT
                    else HTTPStatus.BAD_REQUEST
                )
                self._send_json(status, {"error": exc.code.value, "detail": exc.message})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "BAD_REQUEST", "detail": str(exc)},
                )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    engine: SolarCalibrationEngine | None = None,
) -> SolarCalibrationHTTPServer:
    active_engine = engine or SolarCalibrationEngine()
    return SolarCalibrationHTTPServer((host, port), active_engine)
