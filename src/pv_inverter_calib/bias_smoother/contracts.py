from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class SmootherErrorCode(str, Enum):
    NON_CAUSAL_TIMESTAMP = "NON_CAUSAL_TIMESTAMP"
    INVALID_CONFIG = "INVALID_CONFIG"


class CausalOrderError(ValueError):
    def __init__(self, string_key: str, timestamp_sec: int, last_timestamp_sec: int) -> None:
        super().__init__(
            f"Non-causal timestamp {timestamp_sec} < {last_timestamp_sec} for {string_key}"
        )
        self.code = SmootherErrorCode.NON_CAUSAL_TIMESTAMP
        self.string_key = string_key
        self.timestamp_sec = timestamp_sec
        self.last_timestamp_sec = last_timestamp_sec


@dataclass(frozen=True)
class BiasSmootherConfig:
    prior_bias_kw: float = 0.0
    shrinkage_pseudo_count: float = 12.0
    ewma_alpha: float = 0.25
    transient_csi_threshold: float = 1.25
    transient_alpha_damping: float = 0.35

    def __post_init__(self) -> None:
        if self.shrinkage_pseudo_count < 0.0:
            raise ValueError("shrinkage_pseudo_count must be >= 0")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1]")
        if not (0.0 < self.transient_alpha_damping <= 1.0):
            raise ValueError("transient_alpha_damping must be in (0, 1]")


@dataclass(frozen=True)
class BiasEstimate:
    event_id: str
    array_id: str
    string_id: str
    timestamp_sec: int
    sample_count: int
    raw_residual_kw: float
    causal_ewma_kw: float
    shrunk_bias_kw: float
    shrinkage_weight: float
    prior_bias_kw: float
    cloud_transient_damped: bool
    is_low_sample: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "array_id": self.array_id,
            "string_id": self.string_id,
            "timestamp_sec": self.timestamp_sec,
            "sample_count": self.sample_count,
            "raw_residual_kw": self.raw_residual_kw,
            "causal_ewma_kw": self.causal_ewma_kw,
            "shrunk_bias_kw": self.shrunk_bias_kw,
            "shrinkage_weight": self.shrinkage_weight,
            "prior_bias_kw": self.prior_bias_kw,
            "cloud_transient_damped": self.cloud_transient_damped,
            "is_low_sample": self.is_low_sample,
        }


@dataclass(frozen=True)
class StringBiasState:
    array_id: str
    string_id: str
    sample_count: int
    last_timestamp_sec: int
    causal_ewma_kw: float
    shrunk_bias_kw: float
    shrinkage_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "array_id": self.array_id,
            "string_id": self.string_id,
            "sample_count": self.sample_count,
            "last_timestamp_sec": self.last_timestamp_sec,
            "causal_ewma_kw": self.causal_ewma_kw,
            "shrunk_bias_kw": self.shrunk_bias_kw,
            "shrinkage_weight": self.shrinkage_weight,
        }
