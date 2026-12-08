from __future__ import annotations

from bisect import bisect_left
from collections import deque
import math
import threading
from typing import Iterable, Sequence

from ..irrad_stream.contracts import HarmonizedReading, TelemetryState
from ..solar_ledger.contracts import CalibrationProfile
from .contracts import (
    BaselineSupport,
    DriftReport,
    DriftRetractionResult,
    DriftStatus,
    DriftWindowConfig,
)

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
    # Bin by binary search, matching the original rule "first i where
    # v <= edges[i+1]", defaulting to the last bin. bisect_left on the upper
    # edges counts upper edges strictly less than v, which is exactly that first
    # index (so v == an edge lands in the lower adjacent bin, as the linear scan
    # did). Replaces the O(bins * n) inner scan with O(n log bins).
    upper_edges = edges[1:]
    for v in values:
        idx = bisect_left(upper_edges, v)
        if idx >= num_bins:
            idx = num_bins - 1
        counts[idx] += 1.0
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
        horizon = config.baseline_size + config.active_size
        # Parallel primitive deques form the ordered replay journal. Avoiding a
        # per-sample object keeps the steady-state allocation and GC footprint
        # close to the legacy window-only monitor; the bound makes per-array
        # memory independent of stream length.
        self.journal_event_ids: deque[str] = deque(maxlen=horizon)
        self.journal_irrad: deque[float] = deque(maxlen=horizon)
        self.journal_res: deque[float] = deque(maxlen=horizon)
        self.journal_tombstoned: deque[bool] = deque(maxlen=horizon)
        # O(1) membership over the live (non-tombstoned) daylight event ids.
        self.live_event_ids: set[str] = set()
        self.skipped_event_ids: deque[str] = deque(maxlen=horizon)
        self.baseline_irrad: deque[float] = deque(maxlen=config.baseline_size)
        self.active_irrad: deque[float] = deque(maxlen=config.active_size)
        self.baseline_res: deque[float] = deque(maxlen=config.baseline_size)
        self.active_res: deque[float] = deque(maxlen=config.active_size)
        self.skipped_non_daylight: int = 0
        # Incremental count of tombstoned entries still held in the journal, so
        # report building never scans the bounded journal on every observation.
        self.tombstoned_count: int = 0
        # Memoized drift metrics, invalidated whenever a window changes. The
        # baseline-roll check and the final report within one observation share
        # a single computation instead of recomputing the histograms twice.
        self.metrics_dirty: bool = True
        self.cached_metrics: _DriftMetrics | None = None


class _DriftMetrics:
    """Internal computed drift state shared by the insert path and reports."""

    __slots__ = (
        "irr_js",
        "irr_psi",
        "res_js",
        "res_psi",
        "med_shift",
        "composite",
        "support",
        "comparable_count",
        "band_lo",
        "band_hi",
        "has_residual_evidence",
        "status",
        "is_alert",
    )

    def __init__(self) -> None:
        self.irr_js = 0.0
        self.irr_psi = 0.0
        self.res_js = 0.0
        self.res_psi = 0.0
        self.med_shift = 0.0
        self.composite = 0.0
        self.support = BaselineSupport.NOT_APPLICABLE
        self.comparable_count = 0
        self.band_lo = 0.0
        self.band_hi = 0.0
        self.has_residual_evidence = False
        self.status = DriftStatus.INSUFFICIENT_DAYLIGHT
        self.is_alert = False


class SkyDriftMonitor:
    """Thread-safe sliding-window drift monitor with withdrawable observations.

    Every retained daylight sample is kept in an ordered journal. Withdrawing an
    inaccurate observation tombstones it and deterministically rebuilds the
    baseline/active windows by replaying the surviving samples, so a post-
    withdrawal report is identical to a fresh replay fed only the same valid
    observations.
    """

    def __init__(
        self,
        profile: CalibrationProfile,
        config: DriftWindowConfig | None = None,
    ) -> None:
        self._profile = profile
        self._config = config or DriftWindowConfig()
        self._windows: dict[str, _ArrayDriftWindows] = {}
        self._lock = threading.RLock()

    @property
    def calibration_version(self) -> int:
        return self._profile.version

    def sync_profile(self, profile: CalibrationProfile) -> None:
        with self._lock:
            self._profile = profile
            # Thresholds live on the profile; invalidate every cached decision.
            for win in self._windows.values():
                win.metrics_dirty = True

    def _window_for(self, array_id: str) -> _ArrayDriftWindows:
        win = self._windows.get(array_id)
        if win is None:
            win = _ArrayDriftWindows(self._config)
            self._windows[array_id] = win
        return win

    def _metrics(self, win: _ArrayDriftWindows) -> _DriftMetrics:
        """Return memoized drift metrics, recomputing only after a window change."""
        if win.metrics_dirty or win.cached_metrics is None:
            win.cached_metrics = self._compute_drift_metrics(win)
            win.metrics_dirty = False
        return win.cached_metrics

    def _insert_daylight(
        self,
        win: _ArrayDriftWindows,
        array_id: str,
        irradiance: float,
        residual: float,
    ) -> None:
        """Insert one daylight sample using the causal baseline-roll rule."""
        win.metrics_dirty = True
        if len(win.baseline_irrad) < self._config.baseline_size:
            win.baseline_irrad.append(irradiance)
            win.baseline_res.append(residual)
            return

        if len(win.active_irrad) == self._config.active_size:
            # Slowly roll oldest active sample into baseline only when drift is quiet,
            # keeping baseline responsive without masking sudden cloud-regime shifts.
            oldest_irr = win.active_irrad[0]
            oldest_res = win.active_res[0]
            if not self._metrics(win).is_alert:
                win.baseline_irrad.append(oldest_irr)
                win.baseline_res.append(oldest_res)
        win.active_irrad.append(irradiance)
        win.active_res.append(residual)

    def _rebuild(self, win: _ArrayDriftWindows, array_id: str) -> None:
        """Replay every non-tombstoned journal sample through fresh windows."""
        win.metrics_dirty = True
        win.baseline_irrad.clear()
        win.active_irrad.clear()
        win.baseline_res.clear()
        win.active_res.clear()
        for irradiance, residual, is_tombstoned in zip(
            win.journal_irrad, win.journal_res, win.journal_tombstoned
        ):
            if is_tombstoned:
                continue
            self._insert_daylight(win, array_id, irradiance, residual)

    def observe(self, reading: HarmonizedReading) -> DriftReport:
        with self._lock:
            win = self._window_for(reading.array_id)
            if reading.state is not TelemetryState.VALID or reading.solar_elevation_deg <= 0.0:
                win.skipped_non_daylight += 1
                win.skipped_event_ids.append(reading.event_id)
                win.metrics_dirty = True
                return self.evaluate(reading.array_id)

            # Defensive idempotency: intake dedupes event ids, but never let a
            # duplicated daylight event enter the replay journal twice.
            if reading.event_id in win.live_event_ids:
                return self.evaluate(reading.array_id)

            if len(win.journal_event_ids) == win.journal_event_ids.maxlen:
                # The bounded journal is about to evict its oldest entry; keep
                # the O(1) membership set and tombstone counter in sync.
                evicted_id = win.journal_event_ids[0]
                win.live_event_ids.discard(evicted_id)
                if win.journal_tombstoned[0]:
                    win.tombstoned_count -= 1
            win.journal_event_ids.append(reading.event_id)
            win.journal_irrad.append(reading.irradiance_wm2)
            win.journal_res.append(reading.residual_kw)
            win.journal_tombstoned.append(False)
            win.live_event_ids.add(reading.event_id)
            self._insert_daylight(
                win,
                reading.array_id,
                reading.irradiance_wm2,
                reading.residual_kw,
            )
            return self.evaluate(reading.array_id)

    def observe_batch(self, readings: Iterable[HarmonizedReading]) -> dict[str, DriftReport]:
        with self._lock:
            touched: set[str] = set()
            for reading in readings:
                self.observe(reading)
                touched.add(reading.array_id)
            return {aid: self.evaluate(aid) for aid in sorted(touched)}

    def retract_observation(self, array_id: str, event_id: str) -> DriftRetractionResult:
        return self.retract_observations(array_id, [event_id])

    def retract_observations(
        self,
        array_id: str,
        event_ids: Sequence[str],
    ) -> DriftRetractionResult:
        """Withdraw previously ingested observations and rebuild the windows.

        Withdrawn daylight samples can no longer supply drift evidence; the
        resulting report equals a replay containing only the surviving valid
        observations. Night/fault withdrawals only correct the skip counters.
        """
        with self._lock:
            win = self._window_for(array_id)
            requested: list[str] = []
            seen: set[str] = set()
            for raw_id in event_ids:
                event_id = str(raw_id)
                if event_id not in seen:
                    seen.add(event_id)
                    requested.append(event_id)

            removed_daylight: list[str] = []
            removed_skipped: list[str] = []
            unknown: list[str] = []

            for event_id in requested:
                if event_id in win.live_event_ids:
                    for idx, journal_id in enumerate(win.journal_event_ids):
                        if journal_id == event_id and not win.journal_tombstoned[idx]:
                            # deque supports indexed assignment of existing slots.
                            win.journal_tombstoned[idx] = True
                            win.live_event_ids.discard(event_id)
                            win.tombstoned_count += 1
                            removed_daylight.append(event_id)
                            break
                    continue

                if event_id in win.skipped_event_ids:
                    win.skipped_event_ids = deque(
                        (eid for eid in win.skipped_event_ids if eid != event_id),
                        maxlen=win.skipped_event_ids.maxlen,
                    )
                    win.skipped_non_daylight = max(0, win.skipped_non_daylight - 1)
                    win.metrics_dirty = True
                    removed_skipped.append(event_id)
                else:
                    unknown.append(event_id)

            if removed_daylight:
                self._rebuild(win, array_id)

            report = self.evaluate(array_id)
            return DriftRetractionResult(
                array_id=array_id,
                requested_event_ids=tuple(requested),
                removed_daylight_event_ids=tuple(removed_daylight),
                removed_skipped_event_ids=tuple(removed_skipped),
                unknown_event_ids=tuple(unknown),
                retained_daylight_count=len(win.baseline_irrad) + len(win.active_irrad),
                report=report,
            )

    def seed_baseline(
        self,
        array_id: str,
        irradiance_samples: Sequence[float],
        residual_samples: Sequence[float],
    ) -> None:
        with self._lock:
            win = self._window_for(array_id)
            seed_ids: list[str] = []
            seed_irr: list[float] = []
            seed_res: list[float] = []
            for idx, (irr, res) in enumerate(zip(irradiance_samples, residual_samples)):
                if math.isfinite(irr) and math.isfinite(res):
                    seed_ids.append(f"seed-{array_id}-{idx}")
                    seed_irr.append(float(irr))
                    seed_res.append(float(res))

            # Preserve any already-collected active-window observations.
            keep = -self._config.active_size
            survivor_ids = [
                eid
                for eid, tombstoned in zip(win.journal_event_ids, win.journal_tombstoned)
                if not tombstoned
            ][keep:]
            survivor_irr = list(win.journal_irrad)[keep:]
            survivor_res = list(win.journal_res)[keep:]

            horizon = win.journal_event_ids.maxlen
            win.journal_event_ids = deque(seed_ids + survivor_ids, maxlen=horizon)
            win.journal_irrad = deque(seed_irr + survivor_irr, maxlen=horizon)
            win.journal_res = deque(seed_res + survivor_res, maxlen=horizon)
            win.journal_tombstoned = deque(
                [False] * len(win.journal_event_ids), maxlen=horizon
            )
            win.live_event_ids = set(win.journal_event_ids)
            win.tombstoned_count = 0
            self._rebuild(win, array_id)

    def _comparability_band(
        self,
        active_irrad: Sequence[float],
    ) -> tuple[float, float]:
        a_lo = min(active_irrad)
        a_hi = max(active_irrad)
        margin = max(
            (a_hi - a_lo) * self._config.irradiance_band_relative_margin,
            _SPAN_EPS,
        )
        return a_lo - margin, a_hi + margin

    def _baseline_support(
        self,
        win: _ArrayDriftWindows,
        band_lo: float,
        band_hi: float,
    ) -> tuple[BaselineSupport, int]:
        """Decide which retained baseline samples can still back an alert.

        A baseline that still holds the minimum daylight sample count is a
        valid statistical reference and supports alerting even across a full
        cloud-regime change, so sustained under-generation cannot be silently
        missed. Only a sparse baseline (typically after withdrawals) requires
        enough retained samples inside the active irradiance regime; an
        unrelated sparse baseline cannot back an alert and the drift is held
        at WATCH instead of leaving reserve in place.
        """
        comparable = sum(
            1 for irr in win.baseline_irrad if band_lo <= irr <= band_hi
        )
        if len(win.baseline_irrad) >= self._config.min_daylight_samples:
            return BaselineSupport.SUPPORTED, comparable
        if comparable >= self._config.min_comparable_baseline:
            return BaselineSupport.SUPPORTED, comparable
        return BaselineSupport.INSUFFICIENT_COMPARABLE, comparable

    def _compute_drift_metrics(self, win: _ArrayDriftWindows) -> _DriftMetrics:
        m = _DriftMetrics()
        b_cnt = len(win.baseline_irrad)
        a_cnt = len(win.active_irrad)
        threshold = self._profile.drift_alert_threshold

        # Need a usable active window and at least a minimal reference to
        # compute any distribution comparison at all.
        if a_cnt < self._config.min_daylight_samples or b_cnt < 2:
            return m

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

        band_lo, band_hi = self._comparability_band(list(win.active_irrad))
        support, comparable_count = self._baseline_support(win, band_lo, band_hi)

        # Irradiance movement alone (e.g. the morning solar ramp with unchanged
        # forecast error) must never raise an alert; persistent residual
        # under-generation such as soiling still produces residual evidence.
        has_residual_evidence = (
            res_js >= self._config.residual_evidence_js
            or res_psi >= self._config.residual_evidence_psi
            or norm_med_shift >= self._config.residual_evidence_median_shift_frac
        )

        raw_score_crosses = composite >= threshold
        raw_psi_crosses = res_psi >= max(0.25, threshold * 1.6)
        alert_allowed = (
            has_residual_evidence and support is BaselineSupport.SUPPORTED
        )

        if (raw_score_crosses or raw_psi_crosses) and alert_allowed:
            status = DriftStatus.DRIFT_ALERT
            is_alert = True
        elif composite >= threshold * 0.65 or raw_score_crosses or raw_psi_crosses:
            # Keep gated drift visible as WATCH without holding reserve.
            status = DriftStatus.WATCH
            is_alert = False
        else:
            status = DriftStatus.STABLE
            is_alert = False

        m.irr_js = irr_js
        m.irr_psi = irr_psi
        m.res_js = res_js
        m.res_psi = res_psi
        m.med_shift = med_shift
        m.composite = composite
        m.support = support
        m.comparable_count = comparable_count
        m.band_lo = band_lo
        m.band_hi = band_hi
        m.has_residual_evidence = has_residual_evidence
        m.status = status
        m.is_alert = is_alert
        return m

    def evaluate(self, array_id: str) -> DriftReport:
        with self._lock:
            win = self._window_for(array_id)
            b_cnt = len(win.baseline_irrad)
            a_cnt = len(win.active_irrad)
            threshold = self._profile.drift_alert_threshold
            retracted_count = win.tombstoned_count
            m = self._metrics(win)

            return DriftReport(
                array_id=array_id,
                calibration_version=self._profile.version,
                status=m.status,
                baseline_daylight_count=b_cnt,
                active_daylight_count=a_cnt,
                skipped_night_or_fault_count=win.skipped_non_daylight,
                irradiance_js_norm=m.irr_js,
                irradiance_psi=m.irr_psi,
                residual_js_norm=m.res_js,
                residual_psi=m.res_psi,
                residual_median_shift_kw=m.med_shift,
                composite_drift_score=m.composite,
                alert_threshold=threshold,
                is_alert=m.is_alert,
                baseline_support=m.support,
                comparable_baseline_count=m.comparable_count,
                irradiance_band_low_wm2=m.band_lo,
                irradiance_band_high_wm2=m.band_hi,
                retracted_daylight_count=retracted_count,
                has_residual_evidence=m.has_residual_evidence,
            )
