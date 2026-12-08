from __future__ import annotations

import math
from typing import Iterable

from ..irrad_stream.contracts import HarmonizedReading, TelemetryState
from .contracts import AccumulatorSnapshot, ArrayStatsSummary, StatsRegime, ZScoreEvaluation

_ZERO_VAR_EPS = 1e-15


def _neumaier_add(total: float, comp: float, value: float) -> tuple[float, float]:
    t = total + value
    if abs(total) >= abs(value):
        comp += (total - t) + value
    else:
        comp += (value - t) + total
    return t, comp


class BivariateOnlineAccumulator:
    """Anchored Welford/Chan accumulator with Neumaier compensation.

    Stores values relative to the first sample anchor so large baseline offsets
    never suffer precision collapse, and supports exact parallel shard merging.
    """

    def __init__(self) -> None:
        self._count: int = 0
        self._anchor_x: float = 0.0
        self._anchor_y: float = 0.0
        self._mean_dx: float = 0.0
        self._mean_dy: float = 0.0
        self._m2_x: float = 0.0
        self._m2_x_comp: float = 0.0
        self._m2_y: float = 0.0
        self._m2_y_comp: float = 0.0
        self._c_xy: float = 0.0
        self._c_xy_comp: float = 0.0
        self._min_x: float = 0.0
        self._max_x: float = 0.0
        self._min_y: float = 0.0
        self._max_y: float = 0.0

    @property
    def count(self) -> int:
        return self._count

    @property
    def mean_x(self) -> float:
        return self._anchor_x + self._mean_dx if self._count > 0 else 0.0

    @property
    def mean_y(self) -> float:
        return self._anchor_y + self._mean_dy if self._count > 0 else 0.0

    def _effective_m2_x(self) -> float:
        return max(0.0, self._m2_x + self._m2_x_comp)

    def _effective_m2_y(self) -> float:
        return max(0.0, self._m2_y + self._m2_y_comp)

    def _effective_c_xy(self) -> float:
        return self._c_xy + self._c_xy_comp

    def update(self, x: float, y: float = 0.0) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Accumulator only accepts finite numeric observations")
        if self._count == 0:
            self._count = 1
            self._anchor_x = float(x)
            self._anchor_y = float(y)
            self._mean_dx = 0.0
            self._mean_dy = 0.0
            self._min_x = float(x)
            self._max_x = float(x)
            self._min_y = float(y)
            self._max_y = float(y)
            return

        self._count += 1
        rel_x = float(x) - self._anchor_x
        rel_y = float(y) - self._anchor_y
        dx = rel_x - self._mean_dx
        dy = rel_y - self._mean_dy
        self._mean_dx += dx / self._count
        self._mean_dy += dy / self._count
        dx2 = rel_x - self._mean_dx
        dy2 = rel_y - self._mean_dy

        self._m2_x, self._m2_x_comp = _neumaier_add(self._m2_x, self._m2_x_comp, dx * dx2)
        self._m2_y, self._m2_y_comp = _neumaier_add(self._m2_y, self._m2_y_comp, dy * dy2)
        self._c_xy, self._c_xy_comp = _neumaier_add(self._c_xy, self._c_xy_comp, dx * dy2)

        if x < self._min_x:
            self._min_x = float(x)
        if x > self._max_x:
            self._max_x = float(x)
        if y < self._min_y:
            self._min_y = float(y)
        if y > self._max_y:
            self._max_y = float(y)

    def update_many(self, pairs: Iterable[tuple[float, float]]) -> None:
        for x, y in pairs:
            self.update(x, y)

    def merge(self, other: "BivariateOnlineAccumulator") -> None:
        if other._count == 0:
            return
        if self._count == 0:
            self._count = other._count
            self._anchor_x = other._anchor_x
            self._anchor_y = other._anchor_y
            self._mean_dx = other._mean_dx
            self._mean_dy = other._mean_dy
            self._m2_x = other._effective_m2_x()
            self._m2_x_comp = 0.0
            self._m2_y = other._effective_m2_y()
            self._m2_y_comp = 0.0
            self._c_xy = other._effective_c_xy()
            self._c_xy_comp = 0.0
            self._min_x = other._min_x
            self._max_x = other._max_x
            self._min_y = other._min_y
            self._max_y = other._max_y
            return

        n_a = self._count
        n_b = other._count
        n_total = n_a + n_b
        delta_x = (other._anchor_x - self._anchor_x) + (other._mean_dx - self._mean_dx)
        delta_y = (other._anchor_y - self._anchor_y) + (other._mean_dy - self._mean_dy)
        scale = (n_a * n_b) / n_total

        self._mean_dx += delta_x * (n_b / n_total)
        self._mean_dy += delta_y * (n_b / n_total)

        combined_m2_x = self._effective_m2_x() + other._effective_m2_x() + delta_x * delta_x * scale
        combined_m2_y = self._effective_m2_y() + other._effective_m2_y() + delta_y * delta_y * scale
        combined_c_xy = self._effective_c_xy() + other._effective_c_xy() + delta_x * delta_y * scale

        self._m2_x = max(0.0, combined_m2_x)
        self._m2_x_comp = 0.0
        self._m2_y = max(0.0, combined_m2_y)
        self._m2_y_comp = 0.0
        self._c_xy = combined_c_xy
        self._c_xy_comp = 0.0
        self._count = n_total
        self._min_x = min(self._min_x, other._min_x)
        self._max_x = max(self._max_x, other._max_x)
        self._min_y = min(self._min_y, other._min_y)
        self._max_y = max(self._max_y, other._max_y)

    @classmethod
    def combine(cls, shards: Iterable["BivariateOnlineAccumulator"]) -> "BivariateOnlineAccumulator":
        merged = cls()
        for shard in shards:
            merged.merge(shard)
        return merged

    def variance_x(self, ddof: int = 1) -> float:
        if self._count <= ddof:
            return 0.0
        return max(0.0, self._effective_m2_x() / (self._count - ddof))

    def variance_y(self, ddof: int = 1) -> float:
        if self._count <= ddof:
            return 0.0
        return max(0.0, self._effective_m2_y() / (self._count - ddof))

    def std_x(self, ddof: int = 1) -> float:
        return math.sqrt(self.variance_x(ddof=ddof))

    def std_y(self, ddof: int = 1) -> float:
        return math.sqrt(self.variance_y(ddof=ddof))

    def covariance(self, ddof: int = 1) -> float:
        if self._count <= ddof:
            return 0.0
        return self._effective_c_xy() / (self._count - ddof)

    def correlation(self) -> float:
        if self._count < 2:
            return 0.0
        m2_x = self._effective_m2_x()
        m2_y = self._effective_m2_y()
        if m2_x <= _ZERO_VAR_EPS or m2_y <= _ZERO_VAR_EPS:
            return 0.0
        denom = math.sqrt(m2_x * m2_y)
        if denom <= _ZERO_VAR_EPS:
            return 0.0
        raw_corr = self._effective_c_xy() / denom
        return max(-1.0, min(1.0, raw_corr))

    def regime_x(self) -> StatsRegime:
        if self._count < 2:
            return StatsRegime.INSUFFICIENT_SAMPLES
        if self.variance_x(ddof=1) <= _ZERO_VAR_EPS:
            return StatsRegime.DEGENERATE_ZERO_VARIANCE
        return StatsRegime.HEALTHY

    def evaluate_zscore_x(self, value: float, clip_limit: float = 1e6) -> ZScoreEvaluation:
        regime = self.regime_x()
        mean_val = self.mean_x
        std_val = self.std_x(ddof=1)
        if regime is not StatsRegime.HEALTHY or std_val <= _ZERO_VAR_EPS:
            return ZScoreEvaluation(
                value=value,
                mean=mean_val,
                std=0.0,
                z_score=0.0,
                regime=regime,
                is_valid=False,
            )
        delta = (value - self._anchor_x) - self._mean_dx
        raw_z = delta / std_val
        bounded_z = max(-clip_limit, min(clip_limit, raw_z))
        return ZScoreEvaluation(
            value=value,
            mean=mean_val,
            std=std_val,
            z_score=bounded_z,
            regime=StatsRegime.HEALTHY,
            is_valid=True,
        )

    def snapshot(self) -> AccumulatorSnapshot:
        return AccumulatorSnapshot(
            count=self._count,
            anchor_x=self._anchor_x,
            anchor_y=self._anchor_y,
            mean_dx=self._mean_dx,
            mean_dy=self._mean_dy,
            m2_x=self._effective_m2_x(),
            m2_y=self._effective_m2_y(),
            c_xy=self._effective_c_xy(),
            min_x=self._min_x,
            max_x=self._max_x,
            min_y=self._min_y,
            max_y=self._max_y,
        )


class _ArrayAccumulatorBucket:
    def __init__(self) -> None:
        self.acc = BivariateOnlineAccumulator()
        self.night_zero_count: int = 0
        self.trip_count: int = 0
        self.missing_count: int = 0


class ResidualStatsEngine:
    def __init__(self) -> None:
        self._buckets: dict[str, _ArrayAccumulatorBucket] = {}

    def _bucket(self, array_id: str) -> _ArrayAccumulatorBucket:
        bucket = self._buckets.get(array_id)
        if bucket is None:
            bucket = _ArrayAccumulatorBucket()
            self._buckets[array_id] = bucket
        return bucket

    def observe(self, reading: HarmonizedReading) -> ArrayStatsSummary:
        bucket = self._bucket(reading.array_id)
        if reading.state is TelemetryState.VALID:
            bucket.acc.update(reading.residual_kw, reading.irradiance_wm2)
        elif reading.state is TelemetryState.NIGHT_ZERO:
            bucket.night_zero_count += 1
        elif reading.state is TelemetryState.INVERTER_TRIP:
            bucket.trip_count += 1
        else:
            bucket.missing_count += 1
        return self.summarize(reading.array_id)

    def observe_batch(self, readings: Iterable[HarmonizedReading]) -> dict[str, ArrayStatsSummary]:
        touched: set[str] = set()
        for reading in readings:
            self.observe(reading)
            touched.add(reading.array_id)
        return {array_id: self.summarize(array_id) for array_id in sorted(touched)}

    def merge_array_shard(self, array_id: str, shard: BivariateOnlineAccumulator) -> ArrayStatsSummary:
        bucket = self._bucket(array_id)
        bucket.acc.merge(shard)
        return self.summarize(array_id)

    def evaluate_residual_zscore(self, array_id: str, residual_kw: float) -> ZScoreEvaluation:
        return self._bucket(array_id).acc.evaluate_zscore_x(residual_kw)

    def summarize(self, array_id: str) -> ArrayStatsSummary:
        bucket = self._bucket(array_id)
        acc = bucket.acc
        return ArrayStatsSummary(
            array_id=array_id,
            valid_count=acc.count,
            night_zero_count=bucket.night_zero_count,
            trip_count=bucket.trip_count,
            missing_count=bucket.missing_count,
            residual_mean_kw=acc.mean_x,
            residual_variance_kw2=acc.variance_x(ddof=1),
            residual_std_kw=acc.std_x(ddof=1),
            irradiance_mean_wm2=acc.mean_y,
            irradiance_std_wm2=acc.std_y(ddof=1),
            covariance_res_irrad=acc.covariance(ddof=1),
            correlation_res_irrad=acc.correlation(),
            regime=acc.regime_x(),
            snapshot=acc.snapshot(),
        )
