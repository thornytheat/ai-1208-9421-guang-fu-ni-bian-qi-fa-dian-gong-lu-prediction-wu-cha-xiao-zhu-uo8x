from __future__ import annotations

import math
from typing import Iterable

from ..plant_normalizer.contracts import NormalizedTelemetryFrame
from .contracts import (
    BiasEstimate,
    BiasSmootherConfig,
    CausalOrderError,
    StringBiasState,
)


class _MutableStringState:
    def __init__(self, prior_bias_kw: float) -> None:
        self.sample_count: int = 0
        self.last_timestamp_sec: int | None = None
        self.causal_ewma_kw: float = prior_bias_kw
        self.running_mean_kw: float = prior_bias_kw
        self.shrunk_bias_kw: float = prior_bias_kw
        self.shrinkage_weight: float = 0.0


class CausalBiasSmoother:
    """Strictly causal string-level residual bias tracker with empirical-Bayes shrinkage.

    Guarantees zero future lookahead: every emitted estimate depends solely on
    observations at or before its timestamp. Newly commissioned strings with
    few daylight samples shrink strongly toward the plant prior bias.
    """

    def __init__(self, config: BiasSmootherConfig | None = None) -> None:
        self._config = config or BiasSmootherConfig()
        self._strings: dict[tuple[str, str], _MutableStringState] = {}
        self._array_running_count: dict[str, int] = {}
        self._array_running_mean: dict[str, float] = {}

    @property
    def config(self) -> BiasSmootherConfig:
        return self._config

    def update_config(self, config: BiasSmootherConfig) -> None:
        self._config = config

    def _get_or_create(self, array_id: str, string_id: str) -> _MutableStringState:
        key = (array_id, string_id)
        state = self._strings.get(key)
        if state is None:
            state = _MutableStringState(self._effective_prior(array_id))
            self._strings[key] = state
        return state

    def _effective_prior(self, array_id: str) -> float:
        arr_n = self._array_running_count.get(array_id, 0)
        if arr_n <= 0:
            return self._config.prior_bias_kw
        arr_mean = self._array_running_mean.get(array_id, self._config.prior_bias_kw)
        blend = arr_n / (arr_n + max(1.0, self._config.shrinkage_pseudo_count))
        return blend * arr_mean + (1.0 - blend) * self._config.prior_bias_kw

    def _update_array_prior(self, array_id: str, residual_kw: float) -> None:
        count = self._array_running_count.get(array_id, 0) + 1
        prev_mean = self._array_running_mean.get(array_id, 0.0)
        new_mean = prev_mean + (residual_kw - prev_mean) / count
        self._array_running_count[array_id] = count
        self._array_running_mean[array_id] = new_mean

    def observe_frame(self, frame: NormalizedTelemetryFrame) -> BiasEstimate:
        key_label = f"{frame.array_id}/{frame.string_id}"
        state = self._get_or_create(frame.array_id, frame.string_id)

        if state.last_timestamp_sec is not None and frame.timestamp_sec < state.last_timestamp_sec:
            raise CausalOrderError(
                string_key=key_label,
                timestamp_sec=frame.timestamp_sec,
                last_timestamp_sec=state.last_timestamp_sec,
            )

        prior_now = self._effective_prior(frame.array_id)

        if not frame.is_daylight_active or not math.isfinite(frame.raw_residual_kw):
            state.last_timestamp_sec = frame.timestamp_sec
            return BiasEstimate(
                event_id=frame.event_id,
                array_id=frame.array_id,
                string_id=frame.string_id,
                timestamp_sec=frame.timestamp_sec,
                sample_count=state.sample_count,
                raw_residual_kw=0.0,
                causal_ewma_kw=state.causal_ewma_kw,
                shrunk_bias_kw=state.shrunk_bias_kw,
                shrinkage_weight=state.shrinkage_weight,
                prior_bias_kw=prior_now,
                cloud_transient_damped=False,
                is_low_sample=state.sample_count < self._config.shrinkage_pseudo_count,
            )

        is_transient = frame.clear_sky_index > self._config.transient_csi_threshold
        alpha = self._config.ewma_alpha * (
            self._config.transient_alpha_damping if is_transient else 1.0
        )

        if state.sample_count == 0:
            state.causal_ewma_kw = prior_now + alpha * (frame.raw_residual_kw - prior_now)
            state.running_mean_kw = frame.raw_residual_kw
        else:
            state.causal_ewma_kw = (
                (1.0 - alpha) * state.causal_ewma_kw + alpha * frame.raw_residual_kw
            )
            state.running_mean_kw += (
                frame.raw_residual_kw - state.running_mean_kw
            ) / (state.sample_count + 1)

        state.sample_count += 1
        state.last_timestamp_sec = frame.timestamp_sec

        pseudo = self._config.shrinkage_pseudo_count
        weight = state.sample_count / (state.sample_count + pseudo) if (state.sample_count + pseudo) > 0.0 else 1.0
        shrunk = weight * state.causal_ewma_kw + (1.0 - weight) * prior_now
        state.shrunk_bias_kw = shrunk
        state.shrinkage_weight = weight

        self._update_array_prior(frame.array_id, frame.raw_residual_kw)

        return BiasEstimate(
            event_id=frame.event_id,
            array_id=frame.array_id,
            string_id=frame.string_id,
            timestamp_sec=frame.timestamp_sec,
            sample_count=state.sample_count,
            raw_residual_kw=frame.raw_residual_kw,
            causal_ewma_kw=state.causal_ewma_kw,
            shrunk_bias_kw=shrunk,
            shrinkage_weight=weight,
            prior_bias_kw=prior_now,
            cloud_transient_damped=is_transient,
            is_low_sample=state.sample_count < pseudo,
        )

    def smooth_causal_series(
        self,
        frames: Iterable[NormalizedTelemetryFrame],
    ) -> list[BiasEstimate]:
        return [self.observe_frame(frame) for frame in frames]

    def get_string_state(self, array_id: str, string_id: str) -> StringBiasState | None:
        state = self._strings.get((array_id, string_id))
        if state is None:
            return None
        return StringBiasState(
            array_id=array_id,
            string_id=string_id,
            sample_count=state.sample_count,
            last_timestamp_sec=state.last_timestamp_sec or 0,
            causal_ewma_kw=state.causal_ewma_kw,
            shrunk_bias_kw=state.shrunk_bias_kw,
            shrinkage_weight=state.shrinkage_weight,
        )

    def get_array_bias_kw(self, array_id: str) -> float:
        string_states = [
            st for (aid, _), st in self._strings.items() if aid == array_id and st.sample_count > 0
        ]
        if not string_states:
            return self._config.prior_bias_kw
        total_w = sum(max(1e-6, st.shrinkage_weight) for st in string_states)
        return sum(st.shrunk_bias_kw * max(1e-6, st.shrinkage_weight) for st in string_states) / total_w
