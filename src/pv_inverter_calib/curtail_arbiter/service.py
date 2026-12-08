from __future__ import annotations

import hashlib
import math

from ..interval_calib.contracts import CalibratedInterval, OodAnomalyFlag
from ..sky_drift.contracts import DriftReport
from ..solar_ledger.contracts import (
    CalibrationProfile,
    CommandStatus,
    CurtailmentLedgerEntry,
)
from .contracts import (
    CurtailAction,
    CurtailmentDecision,
    DispatchPolicyConfig,
    StaleVersionError,
)


def _build_command_key(
    array_id: str,
    timestamp_sec: int,
    calibration_version: int,
    action: CurtailAction,
) -> str:
    payload = f"{array_id}:{timestamp_sec}:v{calibration_version}:{action.value}".encode("utf-8")
    return f"cmd-{hashlib.sha256(payload).hexdigest()[:20]}"


class CurtailmentArbiter:
    """Grid-dispatch curtailment arbiter bound to active plant calibration version."""

    def __init__(
        self,
        profile: CalibrationProfile,
        config: DispatchPolicyConfig | None = None,
    ) -> None:
        self._profile = profile
        self._config = config or DispatchPolicyConfig()
        self._latest: dict[str, CurtailmentDecision] = {}

    @property
    def calibration_version(self) -> int:
        return self._profile.version

    def sync_profile(self, profile: CalibrationProfile) -> None:
        self._profile = profile

    def verify_version_alignment(
        self,
        interval: CalibratedInterval,
        drift: DriftReport,
    ) -> None:
        expected = self._profile.version
        if interval.calibration_version != expected or drift.calibration_version != expected:
            raise StaleVersionError(
                expected_version=expected,
                interval_version=interval.calibration_version,
                drift_version=drift.calibration_version,
            )

    def decide(
        self,
        interval: CalibratedInterval,
        drift: DriftReport,
        grid_freq_hz: float,
    ) -> CurtailmentDecision:
        self.verify_version_alignment(interval, drift)
        if not math.isfinite(grid_freq_hz):
            raise ValueError("grid_freq_hz must be finite")

        freq_dev = grid_freq_hz - self._profile.nominal_freq_hz
        over_freq = max(0.0, freq_dev)
        under_freq = max(0.0, -freq_dev)
        deadband = self._profile.freq_deadband_hz

        if not interval.is_daylight_active:
            decision = self._finalize_decision(
                interval=interval,
                drift=drift,
                grid_freq_hz=grid_freq_hz,
                freq_dev=freq_dev,
                action=CurtailAction.DISPATCH_NOMINAL,
                curtail_kw=0.0,
                reason_code="NIGHT_STANDBY_NOMINAL",
            )
            self._latest[interval.array_id] = decision
            return decision

        base_kw = max(0.0, interval.bias_adjusted_center_kw)
        exc_p = interval.exceedance_prob
        ramp_cut = self._profile.ramp_curtail_prob_cutoff
        clip_cut = self._profile.emergency_clip_prob_cutoff

        # Severe over-frequency always triggers protective clipping first
        severe_over_freq = over_freq >= deadband * self._config.severe_over_freq_multiplier
        critical_tail_clip = (
            exc_p >= clip_cut and over_freq > deadband
        ) or (
            exc_p >= min(0.95, clip_cut * 1.45) and drift.is_alert and over_freq >= 0.0
        )

        # Protect grid during under-frequency: never aggressively curtail when frequency is low
        if under_freq > deadband:
            if exc_p >= ramp_cut or drift.is_alert or interval.is_ood:
                action = CurtailAction.RESERVE_BUFFER
                curtail_kw = 0.0
                reason = "UNDER_FREQ_RESERVE_HOLD"
            else:
                action = CurtailAction.DISPATCH_NOMINAL
                curtail_kw = 0.0
                reason = "UNDER_FREQ_NOMINAL_SUPPORT"
        elif severe_over_freq or critical_tail_clip:
            action = CurtailAction.EMERGENCY_CLIP
            freq_ratio = min(1.0, over_freq / max(1e-6, deadband * 5.0))
            prob_ratio = min(1.0, exc_p / max(1e-6, clip_cut))
            clip_frac = min(
                self._config.emergency_clip_max_fraction,
                max(0.25, 0.35 * freq_ratio + 0.25 * prob_ratio),
            )
            curtail_kw = round(base_kw * clip_frac, 3)
            reason = "SEVERE_OVER_FREQ_CLIP" if severe_over_freq else "CRITICAL_TAIL_EMERGENCY_CLIP"
        elif (
            self._config.transient_curtail_guard_enabled
            and interval.ood_flag is OodAnomalyFlag.CLOUD_EDGE_IRRADIANCE_SPIKE
            and over_freq <= deadband
            and exc_p < clip_cut
        ):
            # Avoid excessive solar curtailment on brief cloud-edge spikes when grid frequency is calm
            action = CurtailAction.RESERVE_BUFFER
            curtail_kw = 0.0
            reason = "CLOUD_EDGE_TRANSIENT_BUFFER"
        elif exc_p >= ramp_cut or (
            over_freq > deadband and (exc_p >= ramp_cut * 0.55 or drift.is_alert)
        ):
            action = CurtailAction.RAMP_CURTAIL
            excess_prob = max(0.0, exc_p - ramp_cut * 0.5)
            ramp_frac = min(
                self._config.ramp_curtail_max_fraction,
                max(0.05, 0.5 * excess_prob + 0.08 * (over_freq / max(1e-6, deadband))),
            )
            curtail_kw = round(base_kw * ramp_frac, 3)
            reason = "OVER_FREQ_RAMP_CURTAIL" if over_freq > deadband else "TAIL_RISK_RAMP_CURTAIL"
        elif drift.is_alert or interval.is_ood or exc_p >= ramp_cut * 0.5:
            action = CurtailAction.RESERVE_BUFFER
            curtail_kw = 0.0
            if drift.is_alert:
                reason = "DRIFT_ALERT_RESERVE_BUFFER"
            elif interval.is_ood:
                reason = "OOD_ANOMALY_RESERVE_BUFFER"
            else:
                reason = "ELEVATED_UNCERTAINTY_BUFFER"
        else:
            action = CurtailAction.DISPATCH_NOMINAL
            curtail_kw = 0.0
            reason = "NOMINAL_CLEAR_DISPATCH"

        decision = self._finalize_decision(
            interval=interval,
            drift=drift,
            grid_freq_hz=grid_freq_hz,
            freq_dev=freq_dev,
            action=action,
            curtail_kw=curtail_kw,
            reason_code=reason,
        )
        self._latest[interval.array_id] = decision
        return decision

    def _finalize_decision(
        self,
        interval: CalibratedInterval,
        drift: DriftReport,
        grid_freq_hz: float,
        freq_dev: float,
        action: CurtailAction,
        curtail_kw: float,
        reason_code: str,
    ) -> CurtailmentDecision:
        base_kw = max(0.0, interval.bias_adjusted_center_kw)
        bounded_curtail = max(0.0, min(base_kw, curtail_kw))
        target_export = max(0.0, round(base_kw - bounded_curtail, 3))
        cmd_key = _build_command_key(
            array_id=interval.array_id,
            timestamp_sec=interval.timestamp_sec,
            calibration_version=self._profile.version,
            action=action,
        )
        return CurtailmentDecision(
            command_key=cmd_key,
            array_id=interval.array_id,
            timestamp_sec=interval.timestamp_sec,
            calibration_version=self._profile.version,
            action=action,
            curtail_kw=bounded_curtail,
            target_export_kw=target_export,
            exceedance_prob=interval.exceedance_prob,
            grid_freq_hz=grid_freq_hz,
            freq_deviation_hz=round(freq_dev, 5),
            drift_alert=drift.is_alert,
            ood_flag=interval.ood_flag.value,
            reason_code=reason_code,
        )

    @staticmethod
    def to_ledger_entry(decision: CurtailmentDecision) -> CurtailmentLedgerEntry:
        return CurtailmentLedgerEntry(
            command_key=decision.command_key,
            array_id=decision.array_id,
            calibration_version=decision.calibration_version,
            action=decision.action.value,
            curtail_kw=decision.curtail_kw,
            exceedance_prob=decision.exceedance_prob,
            grid_freq_hz=decision.grid_freq_hz,
            reason_code=decision.reason_code,
            status=CommandStatus.ACTIVE,
            created_at_sec=decision.timestamp_sec,
            invalidated_by_version=None,
        )

    def latest_decision(self, array_id: str) -> CurtailmentDecision | None:
        return self._latest.get(array_id)
