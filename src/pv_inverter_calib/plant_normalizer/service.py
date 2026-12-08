from __future__ import annotations

import math
from typing import Iterable, Sequence

from ..irrad_stream.contracts import HarmonizedReading, TelemetryState
from ..solar_ledger.contracts import CalibrationProfile
from .contracts import ArrayScaleParameters, ElevationBand, NormalizedTelemetryFrame

_SCALE_EPS = 1e-12


def classify_elevation_band(solar_elevation_deg: float) -> ElevationBand:
    if solar_elevation_deg <= 0.0:
        return ElevationBand.NIGHT
    if solar_elevation_deg < 20.0:
        return ElevationBand.LOW_SUN
    if solar_elevation_deg < 50.0:
        return ElevationBand.MID_SUN
    return ElevationBand.HIGH_SUN


def clear_sky_envelope_wm2(solar_elevation_deg: float, nominal_irradiance_wm2: float) -> float:
    if solar_elevation_deg <= 0.0:
        return 0.0
    sin_el = math.sin(math.radians(min(90.0, solar_elevation_deg)))
    air_mass = 1.0 / max(0.08, sin_el)
    transmittance = 0.7 ** (air_mass ** 0.678)
    envelope = nominal_irradiance_wm2 * 1.361 * sin_el * transmittance
    return max(25.0, envelope)


class _AffineScaler:
    """Online centered mean/std tracker preserving exact affine invariance."""

    def __init__(self) -> None:
        self.count: int = 0
        self.anchor: float = 0.0
        self.mean_delta: float = 0.0
        self.m2: float = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            return
        if self.count == 0:
            self.count = 1
            self.anchor = float(value)
            self.mean_delta = 0.0
            self.m2 = 0.0
            return
        self.count += 1
        rel = float(value) - self.anchor
        d1 = rel - self.mean_delta
        self.mean_delta += d1 / self.count
        d2 = rel - self.mean_delta
        self.m2 = max(0.0, self.m2 + d1 * d2)

    @property
    def center(self) -> float:
        return self.anchor + self.mean_delta if self.count > 0 else 0.0

    @property
    def scale(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / (self.count - 1)))

    def transform(self, value: float) -> tuple[float, bool]:
        std = self.scale
        if self.count < 2 or std <= _SCALE_EPS:
            return 0.0, True
        centered = (float(value) - self.anchor) - self.mean_delta
        return centered / std, False


class _BandNormalizerState:
    def __init__(self, rated_capacity_kw: float) -> None:
        self.rated_capacity_kw = rated_capacity_kw
        self.residual_scaler = _AffineScaler()
        self.irradiance_scaler = _AffineScaler()


class PlantNormalizer:
    def __init__(self, profile: CalibrationProfile) -> None:
        self._profile = profile
        self._states: dict[tuple[str, ElevationBand], _BandNormalizerState] = {}

    @property
    def active_profile(self) -> CalibrationProfile:
        return self._profile

    @property
    def calibration_version(self) -> int:
        return self._profile.version

    def sync_profile(self, profile: CalibrationProfile) -> None:
        self._profile = profile

    def _state_for(
        self,
        array_id: str,
        band: ElevationBand,
        rated_capacity_kw: float,
    ) -> _BandNormalizerState:
        key = (array_id, band)
        state = self._states.get(key)
        if state is None:
            cap = rated_capacity_kw if rated_capacity_kw > 0.0 else self._profile.nominal_capacity_kw
            state = _BandNormalizerState(rated_capacity_kw=cap)
            self._states[key] = state
        return state

    def fit_transform_reading(self, reading: HarmonizedReading) -> NormalizedTelemetryFrame:
        band = classify_elevation_band(reading.solar_elevation_deg)
        capacity = (
            reading.rated_capacity_kw
            if reading.rated_capacity_kw > 0.0
            else self._profile.nominal_capacity_kw
        )
        state = self._state_for(reading.array_id, band, capacity)

        if reading.state is not TelemetryState.VALID or band is ElevationBand.NIGHT:
            return NormalizedTelemetryFrame(
                event_id=reading.event_id,
                array_id=reading.array_id,
                string_id=reading.string_id,
                timestamp_sec=reading.timestamp_sec,
                calibration_version=self._profile.version,
                elevation_band=band,
                capacity_pu_residual=0.0,
                standardized_residual=0.0,
                clear_sky_index=0.0,
                irradiance_zscore=0.0,
                rated_capacity_kw=capacity,
                raw_residual_kw=0.0,
                raw_irradiance_wm2=reading.irradiance_wm2,
                is_daylight_active=False,
                is_scale_degenerate=True,
            )

        pu_residual = reading.residual_kw / capacity
        state.residual_scaler.update(reading.residual_kw)
        state.irradiance_scaler.update(reading.irradiance_wm2)

        std_res, res_deg = state.residual_scaler.transform(reading.residual_kw)
        std_irr, _ = state.irradiance_scaler.transform(reading.irradiance_wm2)

        clear_sky_wm2 = clear_sky_envelope_wm2(
            reading.solar_elevation_deg,
            self._profile.nominal_irradiance_wm2,
        )
        csi = reading.irradiance_wm2 / clear_sky_wm2 if clear_sky_wm2 > _SCALE_EPS else 0.0

        return NormalizedTelemetryFrame(
            event_id=reading.event_id,
            array_id=reading.array_id,
            string_id=reading.string_id,
            timestamp_sec=reading.timestamp_sec,
            calibration_version=self._profile.version,
            elevation_band=band,
            capacity_pu_residual=pu_residual,
            standardized_residual=std_res,
            clear_sky_index=csi,
            irradiance_zscore=std_irr,
            rated_capacity_kw=capacity,
            raw_residual_kw=reading.residual_kw,
            raw_irradiance_wm2=reading.irradiance_wm2,
            is_daylight_active=True,
            is_scale_degenerate=res_deg,
        )

    def fit_transform_batch(
        self,
        readings: Iterable[HarmonizedReading],
    ) -> list[NormalizedTelemetryFrame]:
        return [self.fit_transform_reading(r) for r in readings]

    def get_scale_parameters(
        self,
        array_id: str,
        band: ElevationBand,
    ) -> ArrayScaleParameters:
        state = self._states.get((array_id, band))
        if state is None:
            return ArrayScaleParameters(
                array_id=array_id,
                elevation_band=band,
                calibration_version=self._profile.version,
                sample_count=0,
                residual_center_kw=0.0,
                residual_scale_kw=0.0,
                irradiance_center_wm2=0.0,
                irradiance_scale_wm2=0.0,
                rated_capacity_kw=self._profile.nominal_capacity_kw,
                is_degenerate_scale=True,
            )
        res_scale = state.residual_scaler.scale
        return ArrayScaleParameters(
            array_id=array_id,
            elevation_band=band,
            calibration_version=self._profile.version,
            sample_count=state.residual_scaler.count,
            residual_center_kw=state.residual_scaler.center,
            residual_scale_kw=res_scale,
            irradiance_center_wm2=state.irradiance_scaler.center,
            irradiance_scale_wm2=state.irradiance_scaler.scale,
            rated_capacity_kw=state.rated_capacity_kw,
            is_degenerate_scale=(state.residual_scaler.count < 2 or res_scale <= _SCALE_EPS),
        )

    @staticmethod
    def standardize_affine_invariant(values: Sequence[float]) -> tuple[list[float], float, float]:
        """Standardize a finite 1-D series preserving strict affine invariance."""
        scaler = _AffineScaler()
        for val in values:
            scaler.update(val)
        center = scaler.center
        scale = scaler.scale
        if scaler.count < 2 or scale <= _SCALE_EPS:
            return [0.0 for _ in values], center, 0.0
        out = [scaler.transform(val)[0] for val in values]
        return out, center, scale
