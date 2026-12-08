from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from .contracts import (
    AuditRecord,
    CalibrationProfile,
    CommandStatus,
    CurtailmentLedgerEntry,
    LedgerError,
    LedgerErrorCode,
    VersionTransitionResult,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS calibration_profiles (
    version INTEGER PRIMARY KEY,
    plant_id TEXT NOT NULL,
    nominal_capacity_kw REAL NOT NULL,
    nominal_irradiance_wm2 REAL NOT NULL,
    max_physical_irradiance_wm2 REAL NOT NULL,
    reserve_margin_kw REAL NOT NULL,
    ramp_curtail_prob_cutoff REAL NOT NULL,
    emergency_clip_prob_cutoff REAL NOT NULL,
    drift_alert_threshold REAL NOT NULL,
    nominal_freq_hz REAL NOT NULL,
    freq_deadband_hz REAL NOT NULL,
    prior_bias_kw REAL NOT NULL,
    shrinkage_pseudo_count REAL NOT NULL,
    ewma_alpha REAL NOT NULL,
    updated_by TEXT NOT NULL,
    created_at_sec INTEGER NOT NULL,
    rolled_back_from INTEGER,
    is_active INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS curtailment_ledger (
    command_key TEXT PRIMARY KEY,
    array_id TEXT NOT NULL,
    calibration_version INTEGER NOT NULL,
    action TEXT NOT NULL,
    curtail_kw REAL NOT NULL,
    exceedance_prob REAL NOT NULL,
    grid_freq_hz REAL NOT NULL,
    reason_code TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at_sec INTEGER NOT NULL,
    invalidated_by_version INTEGER
);

CREATE INDEX IF NOT EXISTS idx_curtailment_array_ver
ON curtailment_ledger (array_id, calibration_version, status);

CREATE TABLE IF NOT EXISTS calibration_audit (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    transition_type TEXT NOT NULL,
    from_version INTEGER NOT NULL,
    to_version INTEGER NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    invalidated_count INTEGER NOT NULL,
    created_at_sec INTEGER NOT NULL
);
"""


def default_calibration_profile(plant_id: str = "SOLAR-WEST-04") -> CalibrationProfile:
    return CalibrationProfile(
        version=1,
        plant_id=plant_id,
        nominal_capacity_kw=2500.0,
        nominal_irradiance_wm2=1000.0,
        max_physical_irradiance_wm2=1450.0,
        reserve_margin_kw=120.0,
        ramp_curtail_prob_cutoff=0.12,
        emergency_clip_prob_cutoff=0.30,
        drift_alert_threshold=0.18,
        nominal_freq_hz=50.0,
        freq_deadband_hz=0.05,
        prior_bias_kw=0.0,
        shrinkage_pseudo_count=12.0,
        ewma_alpha=0.25,
        updated_by="grid_bootstrap",
        created_at_sec=int(time.time()),
        rolled_back_from=None,
    )


class SolarCalibrationLedger:
    def __init__(
        self,
        db_path: str | Path,
        initial_profile: CalibrationProfile | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
        self.ensure_default_profile(initial_profile or default_calibration_profile())

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def ensure_default_profile(self, profile: CalibrationProfile) -> CalibrationProfile:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) AS cnt FROM calibration_profiles").fetchone()
            if cur and int(cur["cnt"]) > 0:
                return self.get_active_profile()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._insert_profile_row(profile, is_active=1)
                self._conn.execute(
                    """
                    INSERT INTO calibration_audit (
                        transition_type, from_version, to_version, actor,
                        reason, invalidated_count, created_at_sec
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "BOOTSTRAP",
                        0,
                        profile.version,
                        profile.updated_by,
                        "Initial calibration baseline",
                        0,
                        profile.created_at_sec,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return profile

    def _insert_profile_row(self, profile: CalibrationProfile, is_active: int) -> None:
        self._conn.execute(
            """
            INSERT INTO calibration_profiles (
                version, plant_id, nominal_capacity_kw, nominal_irradiance_wm2,
                max_physical_irradiance_wm2, reserve_margin_kw, ramp_curtail_prob_cutoff,
                emergency_clip_prob_cutoff, drift_alert_threshold, nominal_freq_hz,
                freq_deadband_hz, prior_bias_kw, shrinkage_pseudo_count, ewma_alpha,
                updated_by, created_at_sec, rolled_back_from, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                profile.version,
                profile.plant_id,
                profile.nominal_capacity_kw,
                profile.nominal_irradiance_wm2,
                profile.max_physical_irradiance_wm2,
                profile.reserve_margin_kw,
                profile.ramp_curtail_prob_cutoff,
                profile.emergency_clip_prob_cutoff,
                profile.drift_alert_threshold,
                profile.nominal_freq_hz,
                profile.freq_deadband_hz,
                profile.prior_bias_kw,
                profile.shrinkage_pseudo_count,
                profile.ewma_alpha,
                profile.updated_by,
                profile.created_at_sec,
                profile.rolled_back_from,
                is_active,
            ),
        )

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> CalibrationProfile:
        return CalibrationProfile(
            version=int(row["version"]),
            plant_id=str(row["plant_id"]),
            nominal_capacity_kw=float(row["nominal_capacity_kw"]),
            nominal_irradiance_wm2=float(row["nominal_irradiance_wm2"]),
            max_physical_irradiance_wm2=float(row["max_physical_irradiance_wm2"]),
            reserve_margin_kw=float(row["reserve_margin_kw"]),
            ramp_curtail_prob_cutoff=float(row["ramp_curtail_prob_cutoff"]),
            emergency_clip_prob_cutoff=float(row["emergency_clip_prob_cutoff"]),
            drift_alert_threshold=float(row["drift_alert_threshold"]),
            nominal_freq_hz=float(row["nominal_freq_hz"]),
            freq_deadband_hz=float(row["freq_deadband_hz"]),
            prior_bias_kw=float(row["prior_bias_kw"]),
            shrinkage_pseudo_count=float(row["shrinkage_pseudo_count"]),
            ewma_alpha=float(row["ewma_alpha"]),
            updated_by=str(row["updated_by"]),
            created_at_sec=int(row["created_at_sec"]),
            rolled_back_from=(
                int(row["rolled_back_from"]) if row["rolled_back_from"] is not None else None
            ),
        )

    @staticmethod
    def _row_to_curtailment(row: sqlite3.Row) -> CurtailmentLedgerEntry:
        return CurtailmentLedgerEntry(
            command_key=str(row["command_key"]),
            array_id=str(row["array_id"]),
            calibration_version=int(row["calibration_version"]),
            action=str(row["action"]),
            curtail_kw=float(row["curtail_kw"]),
            exceedance_prob=float(row["exceedance_prob"]),
            grid_freq_hz=float(row["grid_freq_hz"]),
            reason_code=str(row["reason_code"]),
            status=CommandStatus(str(row["status"])),
            created_at_sec=int(row["created_at_sec"]),
            invalidated_by_version=(
                int(row["invalidated_by_version"])
                if row["invalidated_by_version"] is not None
                else None
            ),
        )

    def get_active_profile(self) -> CalibrationProfile:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM calibration_profiles WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise LedgerError(LedgerErrorCode.UNKNOWN_VERSION, "No active calibration profile")
            return self._row_to_profile(row)

    def get_profile(self, version: int) -> CalibrationProfile | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM calibration_profiles WHERE version = ?",
                (version,),
            ).fetchone()
            return self._row_to_profile(row) if row is not None else None

    def list_profiles(self) -> list[CalibrationProfile]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM calibration_profiles ORDER BY version ASC"
            ).fetchall()
            return [self._row_to_profile(r) for r in rows]

    def publish_profile(
        self,
        expected_version: int,
        updates: dict[str, Any],
        actor: str = "grid_operator",
        reason: str = "Grid dispatch parameter revision",
    ) -> VersionTransitionResult:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_row = self._conn.execute(
                    "SELECT * FROM calibration_profiles WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise LedgerError(LedgerErrorCode.UNKNOWN_VERSION, "No active profile")
                current = self._row_to_profile(active_row)
                if current.version != expected_version:
                    raise LedgerError(
                        LedgerErrorCode.VERSION_CONFLICT,
                        f"Expected version {expected_version}, but active version is {current.version}",
                    )
                next_version = current.version + 1
                now_sec = int(time.time())
                merged = current.to_dict()
                allowed_keys = {
                    "nominal_capacity_kw",
                    "nominal_irradiance_wm2",
                    "max_physical_irradiance_wm2",
                    "reserve_margin_kw",
                    "ramp_curtail_prob_cutoff",
                    "emergency_clip_prob_cutoff",
                    "drift_alert_threshold",
                    "nominal_freq_hz",
                    "freq_deadband_hz",
                    "prior_bias_kw",
                    "shrinkage_pseudo_count",
                    "ewma_alpha",
                }
                for key, value in updates.items():
                    if key in allowed_keys:
                        merged[key] = float(value)

                new_profile = CalibrationProfile(
                    version=next_version,
                    plant_id=current.plant_id,
                    nominal_capacity_kw=float(merged["nominal_capacity_kw"]),
                    nominal_irradiance_wm2=float(merged["nominal_irradiance_wm2"]),
                    max_physical_irradiance_wm2=float(merged["max_physical_irradiance_wm2"]),
                    reserve_margin_kw=float(merged["reserve_margin_kw"]),
                    ramp_curtail_prob_cutoff=float(merged["ramp_curtail_prob_cutoff"]),
                    emergency_clip_prob_cutoff=float(merged["emergency_clip_prob_cutoff"]),
                    drift_alert_threshold=float(merged["drift_alert_threshold"]),
                    nominal_freq_hz=float(merged["nominal_freq_hz"]),
                    freq_deadband_hz=float(merged["freq_deadband_hz"]),
                    prior_bias_kw=float(merged["prior_bias_kw"]),
                    shrinkage_pseudo_count=float(merged["shrinkage_pseudo_count"]),
                    ewma_alpha=float(merged["ewma_alpha"]),
                    updated_by=actor,
                    created_at_sec=now_sec,
                    rolled_back_from=None,
                )

                self._conn.execute("UPDATE calibration_profiles SET is_active = 0 WHERE is_active = 1")
                self._insert_profile_row(new_profile, is_active=1)

                inv_cur = self._conn.execute(
                    """
                    UPDATE curtailment_ledger
                    SET status = ?, invalidated_by_version = ?
                    WHERE status = ? AND calibration_version < ?
                    """,
                    (
                        CommandStatus.SUPERSEDED.value,
                        next_version,
                        CommandStatus.ACTIVE.value,
                        next_version,
                    ),
                )
                invalidated = int(inv_cur.rowcount)

                audit_cur = self._conn.execute(
                    """
                    INSERT INTO calibration_audit (
                        transition_type, from_version, to_version, actor,
                        reason, invalidated_count, created_at_sec
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("PUBLISH", current.version, next_version, actor, reason, invalidated, now_sec),
                )
                audit_id = int(audit_cur.lastrowid or 0)
                self._conn.execute("COMMIT")
                return VersionTransitionResult(
                    previous_version=current.version,
                    active_profile=new_profile,
                    invalidated_commands=invalidated,
                    audit_id=audit_id,
                    transition_type="PUBLISH",
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(
        self,
        target_version: int,
        expected_version: int,
        actor: str = "grid_operator",
        reason: str = "Rollback to verified calibration revision",
    ) -> VersionTransitionResult:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_row = self._conn.execute(
                    "SELECT * FROM calibration_profiles WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise LedgerError(LedgerErrorCode.UNKNOWN_VERSION, "No active profile")
                current = self._row_to_profile(active_row)
                if current.version != expected_version:
                    raise LedgerError(
                        LedgerErrorCode.VERSION_CONFLICT,
                        f"Expected version {expected_version}, active is {current.version}",
                    )
                target_row = self._conn.execute(
                    "SELECT * FROM calibration_profiles WHERE version = ?",
                    (target_version,),
                ).fetchone()
                if target_row is None:
                    raise LedgerError(
                        LedgerErrorCode.UNKNOWN_VERSION,
                        f"Target calibration version {target_version} does not exist",
                    )
                target = self._row_to_profile(target_row)
                next_version = current.version + 1
                now_sec = int(time.time())

                restored = CalibrationProfile(
                    version=next_version,
                    plant_id=target.plant_id,
                    nominal_capacity_kw=target.nominal_capacity_kw,
                    nominal_irradiance_wm2=target.nominal_irradiance_wm2,
                    max_physical_irradiance_wm2=target.max_physical_irradiance_wm2,
                    reserve_margin_kw=target.reserve_margin_kw,
                    ramp_curtail_prob_cutoff=target.ramp_curtail_prob_cutoff,
                    emergency_clip_prob_cutoff=target.emergency_clip_prob_cutoff,
                    drift_alert_threshold=target.drift_alert_threshold,
                    nominal_freq_hz=target.nominal_freq_hz,
                    freq_deadband_hz=target.freq_deadband_hz,
                    prior_bias_kw=target.prior_bias_kw,
                    shrinkage_pseudo_count=target.shrinkage_pseudo_count,
                    ewma_alpha=target.ewma_alpha,
                    updated_by=actor,
                    created_at_sec=now_sec,
                    rolled_back_from=target.version,
                )

                self._conn.execute("UPDATE calibration_profiles SET is_active = 0 WHERE is_active = 1")
                self._insert_profile_row(restored, is_active=1)

                inv_cur = self._conn.execute(
                    """
                    UPDATE curtailment_ledger
                    SET status = ?, invalidated_by_version = ?
                    WHERE status = ? AND calibration_version > ?
                    """,
                    (
                        CommandStatus.INVALIDATED.value,
                        next_version,
                        CommandStatus.ACTIVE.value,
                        target.version,
                    ),
                )
                invalidated = int(inv_cur.rowcount)

                audit_cur = self._conn.execute(
                    """
                    INSERT INTO calibration_audit (
                        transition_type, from_version, to_version, actor,
                        reason, invalidated_count, created_at_sec
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "ROLLBACK",
                        current.version,
                        next_version,
                        actor,
                        f"{reason} (target v{target.version})",
                        invalidated,
                        now_sec,
                    ),
                )
                audit_id = int(audit_cur.lastrowid or 0)
                self._conn.execute("COMMIT")
                return VersionTransitionResult(
                    previous_version=current.version,
                    active_profile=restored,
                    invalidated_commands=invalidated,
                    audit_id=audit_id,
                    transition_type="ROLLBACK",
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_curtailment(
        self,
        entry: CurtailmentLedgerEntry,
    ) -> tuple[CurtailmentLedgerEntry, bool]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM curtailment_ledger WHERE command_key = ?",
                    (entry.command_key,),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return self._row_to_curtailment(existing), False
                self._conn.execute(
                    """
                    INSERT INTO curtailment_ledger (
                        command_key, array_id, calibration_version, action,
                        curtail_kw, exceedance_prob, grid_freq_hz, reason_code,
                        status, created_at_sec, invalidated_by_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.command_key,
                        entry.array_id,
                        entry.calibration_version,
                        entry.action,
                        entry.curtail_kw,
                        entry.exceedance_prob,
                        entry.grid_freq_hz,
                        entry.reason_code,
                        entry.status.value,
                        entry.created_at_sec,
                        entry.invalidated_by_version,
                    ),
                )
                self._conn.execute("COMMIT")
                return entry, True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_curtailments(
        self,
        array_id: str | None = None,
        status: CommandStatus | None = None,
    ) -> list[CurtailmentLedgerEntry]:
        query = "SELECT * FROM curtailment_ledger WHERE 1=1"
        params: list[Any] = []
        if array_id is not None:
            query += " AND array_id = ?"
            params.append(array_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status.value)
        query += " ORDER BY created_at_sec ASC, command_key ASC"
        with self._lock:
            rows = self._conn.execute(query, tuple(params)).fetchall()
            return [self._row_to_curtailment(r) for r in rows]

    def list_audit_trail(self) -> list[AuditRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM calibration_audit ORDER BY audit_id ASC"
            ).fetchall()
            return [
                AuditRecord(
                    audit_id=int(r["audit_id"]),
                    transition_type=str(r["transition_type"]),
                    from_version=int(r["from_version"]),
                    to_version=int(r["to_version"]),
                    actor=str(r["actor"]),
                    reason=str(r["reason"]),
                    invalidated_count=int(r["invalidated_count"]),
                    created_at_sec=int(r["created_at_sec"]),
                )
                for r in rows
            ]
