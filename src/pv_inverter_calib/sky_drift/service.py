from __future__ import annotations

from collections import deque
import math
from typing import Iterable, Sequence

from ..irrad_stream.contracts import HarmonizedReading, TelemetryState
from ..solar_ledger.contracts import CalibrationProfile
from .contracts import DriftReport, DriftStatus, DriftWindowConfig

_SPAN_EPS = 1e-9
_LN2 = math.log(2.0)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _quantile_edges(values: Sequence[float], num_bins: int) -> list[float]:
    ordered = sorted(values)
    lo = ordered[0]
    hi = ordered[-1]
    if (hi - lo) <= _SPAN_EPS:
        return [lo, hi]
    edges = [lo]
    for idx in range(1, num_bins):
        q = _quantile(ordered, idx / num_bins)
        if q > edges[-1] + _SPAN_EPS:
            edges.append(q)
    if hi > edges[-1] + _SPAN_EPS:
        edges.append(hi)
    else:
        edges[-1] = hi
    return edges


def _smoothed_histogram_edges(
    values: Sequence[float],
    edges: Sequence[float],
    alpha: float,
) -> list[float]:
    num_bins = max(1, len(edges) - 1)
    counts = [alpha] * num_bins
    for v in values:
        placed = num_bins - 1
        for i in range(num_bins - 1):
            if v <= edges[i + 1]:
                placed = i
                break
        counts[placed] += 1.0
    total = sum(counts)
    return [c / total for c in counts]


def compute_smoothed_js_psi(
    baseline: Sequence[float],
    active: Sequence[float],
    num_bins: int = 8,
    dirichlet_alpha: float = 0.5,
) -> tuple[float, float]:
    """Compute normalized Jensen-Shannon divergence in [0, 1] and smoothed PSI.

    Empty bins are regularized with Dirichlet pseudocounts and degenerate
    constant windows return (0.0, 0.0) instead of collapsing or dividing by zero.
    """
    if not baseline or not active:
        return 0.0, 0.0

    combined = list(baseline) + list(active)
    low = min(combined)
    high = max(combined)
    if (high - low) <= _SPAN_EPS:
        return 0.0, 0.0

    edges = _quantile_edges(combined, num_bins)
    if len(edges) < 2:
        return 0.0, 0.0
    eff_bins = len(edges) - 1

    p = _smoothed_histogram_edges(baseline, edges, dirichlet_alpha)
    q = _smoothed_histogram_edges(active, edges, dirichlet_alpha)

    js_sum = 0.0
    psi_sum = 0.0
    for pi, qi in zip(p, q):
        m = 0.5 * (pi + qi)
        js_sum += 0.5 * pi * math.log(pi / m) + 0.5 * qi * math.log(qi / m)
        psi_sum += (qi - pi) * math.log(qi / pi)

    # Finite-sample null expectation of PSI = KL(Q||P) + KL(P||Q) is (K - 1) * (1/n_b + 1/n_a)
    finite_sample_floor = (eff_bins - 1) * (1.0 / len(baseline) + 1.0 / len(active))
    js_norm = max(0.0, min(1.0, js_sum / _LN2))
    psi_val = max(0.0, psi_sum - finite_sample_floor)
    return js_norm, psi_val


class _ArrayDriftWindows:
    def __init__(self, config: DriftWindowConfig) -> None:
        self.baseline_irrad: deque[float] = deque(maxlen=config.baseline_size)
        self.active_irrad: deque[float] = deque(maxlen=config.active_size)
        self.baseline_res: deque[float] = deque(maxlen=config.baseline_size)
        self.active_res: deque[float] = deque(maxlen=config.active_size)
        self.skipped_non_daylight: int = 0


class SkyDriftMonitor:
    def __init__(
        self,
        profile: CalibrationProfile,
        config: DriftWindowConfig | None = None,
    ) -> None:
        self._profile = profile
        self._config = config or DriftWindowConfig()
        self._windows: dict[str, _ArrayDriftWindows] = {}

    @property
    def calibration_version(self) -> int:
        return self._profile.version

    def sync_profile(self, profile: CalibrationProfile) -> None:
        self._profile = profile

    def _window_for(self, array_id: str) -> _ArrayDriftWindows:
        win = self._windows.get(array_id)
        if win is None:
            win = _ArrayDriftWindows(self._config)
            self._windows[array_id] = win
        return win

    def observe(self, reading: HarmonizedReading) -> DriftReport:
        win = self._window_for(reading.array_id)
        if reading.state is not TelemetryState.VALID or reading.solar_elevation_deg <= 0.0:
            win.skipped_non_daylight += 1
            return self.evaluate(reading.array_id)

        if len(win.baseline_irrad) < self._config.baseline_size:
            win.baseline_irrad.append(reading.irradiance_wm2)
            win.baseline_res.append(reading.residual_kw)
        else:
            if len(win.active_irrad) == self._config.active_size:
                # Slowly roll oldest active sample into baseline only when drift is quiet,
                # keeping baseline responsive without masking sudden cloud-regime shifts.
                oldest_irr = win.active_irrad[0]
                oldest_res = win.active_res[0]
                current_report = self.evaluate(reading.array_id)
                if not current_report.is_alert:
                    win.baseline_irrad.append(oldest_irr)
                    win.baseline_res.append(oldest_res)
            win.active_irrad.append(reading.irradiance_wm2)
            win.active_res.append(reading.residual_kw)

        return self.evaluate(reading.array_id)

    def observe_batch(self, readings: Iterable[HarmonizedReading]) -> dict[str, DriftReport]:
        touched: set[str] = set()
        for reading in readings:
            self.observe(reading)
            touched.add(reading.array_id)
        return {aid: self.evaluate(aid) for aid in sorted(touched)}

    def seed_baseline(
        self,
        array_id: str,
        irradiance_samples: Sequence[float],
        residual_samples: Sequence[float],
    ) -> None:
        win = self._window_for(array_id)
        win.baseline_irrad.clear()
        win.baseline_res.clear()
        for irr, res in zip(irradiance_samples, residual_samples):
            if math.isfinite(irr) and math.isfinite(res):
                win.baseline_irrad.append(float(irr))
                win.baseline_res.append(float(res))

    def evaluate(self, array_id: str) -> DriftReport:
        win = self._window_for(array_id)
        b_cnt = len(win.baseline_irrad)
        a_cnt = len(win.active_irrad)
        threshold = self._profile.drift_alert_threshold

        if b_cnt < self._config.min_daylight_samples or a_cnt < self._config.min_daylight_samples:
            return DriftReport(
                array_id=array_id,
                calibration_version=self._profile.version,
                status=DriftStatus.INSUFFICIENT_DAYLIGHT,
                baseline_daylight_count=b_cnt,
                active_daylight_count=a_cnt,
                skipped_night_or_fault_count=win.skipped_non_daylight,
                irradiance_js_norm=0.0,
                irradiance_psi=0.0,
                residual_js_norm=0.0,
                residual_psi=0.0,
                residual_median_shift_kw=0.0,
                composite_drift_score=0.0,
                alert_threshold=threshold,
                is_alert=False,
            )

        irr_js, irr_psi = compute_smoothed_js_psi(
            list(win.baseline_irrad),
            list(win.active_irrad),
            num_bins=self._config.num_bins,
            dirichlet_alpha=self._config.dirichlet_alpha,
        )
        res_js, res_psi = compute_smoothed_js_psi(
            list(win.baseline_res),
            list(win.active_res),
            num_bins=self._config.num_bins,
            dirichlet_alpha=self._config.dirichlet_alpha,
        )

        b_sorted = sorted(win.baseline_res)
        a_sorted = sorted(win.active_res)
        med_shift = _quantile(a_sorted, 0.5) - _quantile(b_sorted, 0.5)
        b_iqr = max(1.0, _quantile(b_sorted, 0.75) - _quantile(b_sorted, 0.25))
        norm_med_shift = min(1.0, abs(med_shift) / (3.0 * b_iqr))

        composite = min(1.0, 0.35 * irr_js + 0.45 * res_js + 0.20 * norm_med_shift)

        if composite >= threshold or res_psi >= max(0.25, threshold * 1.6):
            status = DriftStatus.DRIFT_ALERT
            is_alert = True
        elif composite >= threshold * 0.65:
            status = DriftStatus.WATCH
            is_alert = False
        else:
            status = DriftStatus.STABLE
            is_alert = False

        return DriftReport(
            array_id=array_id,
            calibration_version=self._profile.version,
            status=status,
            baseline_daylight_count=b_cnt,
            active_daylight_count=a_cnt,
            skipped_night_or_fault_count=win.skipped_non_daylight,
            irradiance_js_norm=irr_js,
            irradiance_psi=irr_psi,
            residual_js_norm=res_js,
            residual_psi=res_psi,
            residual_median_shift_kw=med_shift,
            composite_drift_score=composite,
            alert_threshold=threshold,
            is_alert=is_alert,
        )
