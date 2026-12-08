from __future__ import annotations

import math
from typing import Sequence

from ..bias_smoother.contracts import BiasEstimate
from ..plant_normalizer.contracts import NormalizedTelemetryFrame
from ..residual_stats.contracts import ArrayStatsSummary, StatsRegime
from ..solar_ledger.contracts import CalibrationProfile
from .contracts import CalibratedInterval, IntervalCalibConfig, OodAnomalyFlag

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_EXP_UNDERFLOW_LIMIT = -700.0


def stable_logsumexp(values: Sequence[float]) -> float:
    """Overflow/underflow-safe log-sum-exp over finite or -inf log values."""
    if not values:
        return -math.inf
    finite_vals = [v for v in values if not math.isnan(v)]
    if not finite_vals:
        return -math.inf
    m = max(finite_vals)
    if math.isinf(m):
        return m
    acc = 0.0
    for v in finite_vals:
        diff = v - m
        if diff > _EXP_UNDERFLOW_LIMIT:
            acc += math.exp(diff)
    if acc <= 0.0:
        return -math.inf
    return m + math.log(acc)


def stable_sigmoid(logit: float) -> float:
    """Numerically stable logistic transform without exp overflow."""
    if math.isnan(logit):
        return 0.5
    if logit >= 0.0:
        if logit > 700.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-logit))
    if logit < -700.0:
        return 0.0
    e = math.exp(logit)
    return e / (1.0 + e)


def stable_log_normal_tail(z: float) -> float:
    """Return log P(Z > z) for standard normal Z across arbitrary magnitudes.

    Uses exact erfc for moderate z and asymptotic Mills-ratio log expansion
    for extreme positive z so extreme spikes never underflow to NaN/ValueError.
    """
    if math.isnan(z):
        return math.log(0.5)
    if z <= -8.0:
        return 0.0
    if z <= 5.0:
        p = 0.5 * math.erfc(z / _SQRT2)
        return math.log(max(1e-300, min(1.0, p)))
    # Asymptotic Mills-ratio series valid for z > 5
    z2 = z * z
    inv_z2 = 1.0 / z2
    series = 1.0 - inv_z2 + 3.0 * (inv_z2 * inv_z2) - 15.0 * (inv_z2 ** 3)
    series = max(0.5, series)
    return -0.5 * z2 - math.log(z) - _LOG_SQRT_2PI + math.log(series)


def _safe_exp_prob(log_prob: float) -> float:
    if math.isnan(log_prob) or log_prob <= _EXP_UNDERFLOW_LIMIT:
        return 0.0
    if log_prob >= 0.0:
        return 1.0
    return math.exp(log_prob)


class IntervalCalibrator:
    def __init__(
        self,
        profile: CalibrationProfile,
        config: IntervalCalibConfig | None = None,
    ) -> None:
        self._profile = profile
        self._config = config or IntervalCalibConfig()
        self._latest: dict[str, CalibratedInterval] = {}

    @property
    def calibration_version(self) -> int:
        return self._profile.version

    def sync_profile(self, profile: CalibrationProfile) -> None:
        self._profile = profile

    def _mixture_log_exceedance(
        self,
        z_margin: float,
        irradiance_excess_ratio: float,
        is_cloud_spike: bool,
    ) -> float:
        w_cloud = self._config.cloud_tail_weight
        if is_cloud_spike:
            # Smoothly boost heavy-tail mixture weight under extreme cloud-edge spikes
            spike_logit = 1.5 * irradiance_excess_ratio - 0.5
            w_cloud = max(w_cloud, min(0.75, stable_sigmoid(spike_logit)))
        w_nominal = max(1e-9, 1.0 - w_cloud)
        w_cloud = max(1e-9, w_cloud)

        log_tail_nom = math.log(w_nominal) + stable_log_normal_tail(z_margin)
        z_heavy = z_margin / self._config.cloud_tail_scale_multiplier
        log_tail_cloud = math.log(w_cloud) + stable_log_normal_tail(z_heavy)

        # Two-sided exceedance bounded cleanly in log-space (<= 0.0)
        log_one_sided = stable_logsumexp([log_tail_nom, log_tail_cloud])
        log_two_sided = min(0.0, math.log(2.0) + log_one_sided)
        return log_two_sided

    def calibrate(
        self,
        frame: NormalizedTelemetryFrame,
        stats: ArrayStatsSummary,
        bias: BiasEstimate,
        forecast_kw: float,
    ) -> CalibratedInterval:
        capacity = max(1.0, frame.rated_capacity_kw)
        min_std = capacity * self._config.min_spread_capacity_ratio
        reserve = max(1.0, self._profile.reserve_margin_kw)

        if not frame.is_daylight_active:
            interval = CalibratedInterval(
                array_id=frame.array_id,
                string_id=frame.string_id,
                timestamp_sec=frame.timestamp_sec,
                calibration_version=self._profile.version,
                forecast_kw=forecast_kw,
                bias_adjusted_center_kw=0.0,
                effective_std_kw=0.0,
                lower_bound_kw=0.0,
                upper_bound_kw=0.0,
                reserve_margin_kw=reserve,
                exceedance_prob=0.0,
                log_exceedance_prob=-math.inf,
                standardized_z=0.0,
                irradiance_wm2=frame.raw_irradiance_wm2,
                clear_sky_index=frame.clear_sky_index,
                ood_flag=OodAnomalyFlag.DEGENERATE_NIGHT_OR_FLAT,
                is_ood=False,
                is_daylight_active=False,
            )
            self._latest[frame.array_id] = interval
            return interval

        if stats.regime is StatsRegime.HEALTHY and stats.residual_std_kw > 0.0:
            # Blend empirical spread with minimum capacity floor for small samples
            emp_w = stats.valid_count / (stats.valid_count + 8.0)
            eff_std = max(min_std, emp_w * stats.residual_std_kw + (1.0 - emp_w) * min_std)
        else:
            eff_std = min_std

        irrad_excess = max(
            0.0,
            (frame.raw_irradiance_wm2 - self._profile.max_physical_irradiance_wm2)
            / max(1.0, self._profile.nominal_irradiance_wm2),
        )
        is_cloud_spike = (
            frame.raw_irradiance_wm2 > self._profile.max_physical_irradiance_wm2
            or frame.clear_sky_index > self._config.cloud_edge_csi_cutoff
        )

        # Widen interval smoothly during cloud-edge irradiance spikes without overflow
        spike_inflation = 1.0 + 1.25 * min(4.0, math.log1p(max(0.0, irrad_excess * 4.0)))
        if is_cloud_spike:
            eff_std *= spike_inflation

        center_kw = max(0.0, forecast_kw + bias.shrunk_bias_kw)
        half_width = self._config.coverage_z * eff_std
        lower_kw = max(0.0, center_kw - half_width)
        upper_kw = min(capacity * 1.15, center_kw + half_width)

        residual_dev = abs(frame.raw_residual_kw - bias.shrunk_bias_kw)
        z_obs = residual_dev / eff_std if eff_std > 1e-12 else 0.0

        # Exceedance probability of forecast error breaching the reserve margin,
        # combining structural reserve margin distance and current observed excursion.
        effective_margin = max(0.0, reserve - 0.5 * residual_dev)
        z_margin = effective_margin / eff_std if eff_std > 1e-12 else 0.0
        log_exc = self._mixture_log_exceedance(
            z_margin=z_margin,
            irradiance_excess_ratio=irrad_excess,
            is_cloud_spike=is_cloud_spike,
        )
        exc_prob = _safe_exp_prob(log_exc)

        if is_cloud_spike:
            ood_flag = OodAnomalyFlag.CLOUD_EDGE_IRRADIANCE_SPIKE
            is_ood = True
        elif z_obs >= self._config.ood_z_cutoff:
            ood_flag = OodAnomalyFlag.EXTREME_RESIDUAL_TAIL
            is_ood = True
        else:
            ood_flag = OodAnomalyFlag.NORMAL
            is_ood = False

        interval = CalibratedInterval(
            array_id=frame.array_id,
            string_id=frame.string_id,
            timestamp_sec=frame.timestamp_sec,
            calibration_version=self._profile.version,
            forecast_kw=forecast_kw,
            bias_adjusted_center_kw=center_kw,
            effective_std_kw=eff_std,
            lower_bound_kw=lower_kw,
            upper_bound_kw=upper_kw,
            reserve_margin_kw=reserve,
            exceedance_prob=exc_prob,
            log_exceedance_prob=log_exc,
            standardized_z=z_obs,
            irradiance_wm2=frame.raw_irradiance_wm2,
            clear_sky_index=frame.clear_sky_index,
            ood_flag=ood_flag,
            is_ood=is_ood,
            is_daylight_active=True,
        )
        self._latest[frame.array_id] = interval
        return interval

    def latest_interval(self, array_id: str) -> CalibratedInterval | None:
        return self._latest.get(array_id)
