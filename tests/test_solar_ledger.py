from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from pv_inverter_calib.solar_ledger import (
    CommandStatus,
    CurtailmentLedgerEntry,
    LedgerError,
    LedgerErrorCode,
    SolarCalibrationLedger,
)


class TestSolarLedger(unittest.TestCase):
    def test_sqlite_wal_bootstrap_and_default_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SolarCalibrationLedger(Path(tmp) / "ledger.sqlite3")
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
                active = ledger.get_active_profile()
                self.assertEqual(active.version, 1)
                self.assertEqual(len(ledger.list_audit_trail()), 1)
            finally:
                ledger.close()

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SolarCalibrationLedger(Path(tmp) / "ledger.sqlite3")
            try:
                res = ledger.publish_profile(
                    expected_version=1,
                    updates={"reserve_margin_kw": 95.0},
                    actor="op-1",
                )
                self.assertEqual(res.active_profile.version, 2)
                with self.assertRaises(LedgerError) as ctx:
                    ledger.publish_profile(
                        expected_version=1,
                        updates={"reserve_margin_kw": 80.0},
                        actor="op-2",
                    )
                self.assertEqual(ctx.exception.code, LedgerErrorCode.VERSION_CONFLICT)
            finally:
                ledger.close()

    def test_idempotent_curtailment_command_recording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SolarCalibrationLedger(Path(tmp) / "ledger.sqlite3")
            try:
                entry = CurtailmentLedgerEntry(
                    command_key="cmd-idem-001",
                    array_id="ARR-A01",
                    calibration_version=1,
                    action="RAMP_CURTAIL",
                    curtail_kw=220.0,
                    exceedance_prob=0.19,
                    grid_freq_hz=50.09,
                    reason_code="OVER_FREQ_RAMP_CURTAIL",
                    status=CommandStatus.ACTIVE,
                    created_at_sec=1700070000,
                )
                first, created1 = ledger.record_curtailment(entry)
                second, created2 = ledger.record_curtailment(entry)
                self.assertTrue(created1)
                self.assertFalse(created2)
                self.assertEqual(first.command_key, second.command_key)
                self.assertEqual(len(ledger.list_curtailments("ARR-A01")), 1)
            finally:
                ledger.close()

    def test_rollback_creates_monotonic_revision_and_invalidates_stale_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SolarCalibrationLedger(Path(tmp) / "ledger.sqlite3")
            try:
                ledger.publish_profile(
                    expected_version=1,
                    updates={"ramp_curtail_prob_cutoff": 0.07, "reserve_margin_kw": 80.0},
                    actor="grid_op",
                )
                ledger.record_curtailment(
                    CurtailmentLedgerEntry(
                        command_key="cmd-v2-01",
                        array_id="ARR-A01",
                        calibration_version=2,
                        action="RAMP_CURTAIL",
                        curtail_kw=310.0,
                        exceedance_prob=0.10,
                        grid_freq_hz=50.04,
                        reason_code="TAIL_RISK_RAMP_CURTAIL",
                        status=CommandStatus.ACTIVE,
                        created_at_sec=1700070100,
                    )
                )
                rb = ledger.rollback_to_version(
                    target_version=1,
                    expected_version=2,
                    actor="grid_lead",
                    reason="False positive ramp curtailments",
                )
                self.assertEqual(rb.active_profile.version, 3)
                self.assertEqual(rb.active_profile.rolled_back_from, 1)
                self.assertAlmostEqual(rb.active_profile.ramp_curtail_prob_cutoff, 0.12)
                self.assertEqual(rb.invalidated_commands, 1)

                invalidated = ledger.list_curtailments(status=CommandStatus.INVALIDATED)
                self.assertEqual(len(invalidated), 1)
                self.assertEqual(invalidated[0].command_key, "cmd-v2-01")
                self.assertEqual(invalidated[0].invalidated_by_version, 3)
            finally:
                ledger.close()

    def test_rollback_unknown_version_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SolarCalibrationLedger(Path(tmp) / "ledger.sqlite3")
            try:
                with self.assertRaises(LedgerError) as ctx:
                    ledger.rollback_to_version(target_version=99, expected_version=1)
                self.assertEqual(ctx.exception.code, LedgerErrorCode.UNKNOWN_VERSION)
            finally:
                ledger.close()

    def test_persistence_survives_reopen_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "persist.sqlite3"
            ledger1 = SolarCalibrationLedger(db)
            ledger1.publish_profile(expected_version=1, updates={"reserve_margin_kw": 145.0}, actor="op")
            ledger1.close()

            ledger2 = SolarCalibrationLedger(db)
            try:
                active = ledger2.get_active_profile()
                self.assertEqual(active.version, 2)
                self.assertAlmostEqual(active.reserve_margin_kw, 145.0)
                self.assertEqual(len(ledger2.list_profiles()), 2)
            finally:
                ledger2.close()


if __name__ == "__main__":
    unittest.main()
