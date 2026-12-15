"""Deterministic adaptive bitrate and Raspberry Pi thermal policies."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from imagezmq._opencv import load_cv2


@dataclass(frozen=True)
class AdaptationDecision:
    quality: int
    scale: float
    target_fps: float
    rtt_ewma_ms: float | None
    throughput_ewma_mbps: float | None
    reason: str


@dataclass(frozen=True)
class ThermalDecision:
    fps_scale: float
    quality_cap: int


@dataclass(frozen=True)
class ThermalReading:
    raw_c: float
    smoothed_c: float
    decision: ThermalDecision


class AdaptiveBitrateController:
    """EWMA-driven JPEG quality, scale, and frame-rate control."""

    def __init__(
        self,
        *,
        base_fps: float = 30.0,
        target_rtt_ms: float = 100.0,
        target_throughput_mbps: float = 5.0,
        ewma_alpha: float = 0.2,
        min_quality: int = 35,
        max_quality: int = 92,
        min_scale: float = 0.5,
    ) -> None:
        if not 0 < ewma_alpha <= 1:
            raise ValueError("ewma_alpha must be in (0, 1]")
        if min_quality > max_quality or not 0 < min_scale <= 1:
            raise ValueError("invalid ABR quality/scale bounds")
        if base_fps < 5 or target_rtt_ms <= 0 or target_throughput_mbps <= 0:
            raise ValueError("invalid ABR targets")
        self.base_fps = float(base_fps)
        self.target_rtt_ms = target_rtt_ms
        self.target_throughput_mbps = target_throughput_mbps
        self.alpha = ewma_alpha
        self.min_quality = min_quality
        self.max_quality = max_quality
        self.min_scale = min_scale
        self._quality = min(85, max_quality)
        self._scale = 1.0
        self._fps = float(base_fps)
        self._rtt_ewma: float | None = None
        self._throughput_ewma: float | None = None
        self._healthy_samples = 0
        self._congested_samples = 0

    @staticmethod
    def _ewma(previous: float | None, sample: float, alpha: float) -> float:
        return sample if previous is None else alpha * sample + (1 - alpha) * previous

    def _decision(self, reason: str) -> AdaptationDecision:
        return AdaptationDecision(
            quality=self._quality,
            scale=self._scale,
            target_fps=self._fps,
            rtt_ewma_ms=self._rtt_ewma,
            throughput_ewma_mbps=self._throughput_ewma,
            reason=reason,
        )

    def update(
        self,
        *,
        rtt_ms: float | None = None,
        throughput_mbps: float | None = None,
        congested: bool = False,
    ) -> AdaptationDecision:
        """Advance policy state using newly measured link/credit evidence."""
        if rtt_ms is not None:
            if rtt_ms < 0 or not math.isfinite(rtt_ms):
                raise ValueError("rtt_ms must be finite and nonnegative")
            self._rtt_ewma = self._ewma(self._rtt_ewma, rtt_ms, self.alpha)
        if throughput_mbps is not None:
            if throughput_mbps < 0 or not math.isfinite(throughput_mbps):
                raise ValueError("throughput_mbps must be finite and nonnegative")
            self._throughput_ewma = self._ewma(
                self._throughput_ewma, throughput_mbps, self.alpha
            )

        rtt_congested = self._rtt_ewma is not None and self._rtt_ewma > self.target_rtt_ms
        throughput_congested = (
            self._throughput_ewma is not None
            and self._throughput_ewma > 0
            and self._throughput_ewma < 0.8 * self.target_throughput_mbps
        )
        is_congested = congested or rtt_congested or throughput_congested
        healthy = (
            not is_congested
            and self._rtt_ewma is not None
            and self._rtt_ewma < 60
            and self._throughput_ewma is not None
            and self._throughput_ewma >= 0.95 * self.target_throughput_mbps
        )

        if is_congested:
            self._healthy_samples = 0
            self._congested_samples += 1
            if self._quality > self.min_quality:
                self._quality = max(self.min_quality, self._quality - 5)
            elif self._congested_samples % 3 == 0:
                self._scale = max(self.min_scale, round(self._scale - 0.1, 2))
            self._fps = max(5.0, self._fps - 3)
            return self._decision("congested")

        if healthy:
            self._congested_samples = 0
            self._healthy_samples += 1
            if self._healthy_samples >= 5:
                if self._scale < 1:
                    self._scale = min(1.0, round(self._scale + 0.05, 2))
                else:
                    self._quality = min(self.max_quality, self._quality + 2)
                self._fps = min(self.base_fps, self._fps + 1)
                self._healthy_samples = 0
                return self._decision("recover")
            return self._decision("healthy_wait")

        self._healthy_samples = 0
        self._congested_samples = 0
        return self._decision("stable")

    @staticmethod
    def encode_jpeg(
        image: npt.NDArray[np.uint8],
        decision: AdaptationDecision,
    ) -> tuple[npt.NDArray[np.uint8], bytes]:
        """Return the actual scaled reference and its encoded JPEG bytes."""
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            raise ValueError("ABR JPEG input must be a nonempty 3-channel uint8 image")
        height = max(1, round(image.shape[0] * decision.scale))
        width = max(1, round(image.shape[1] * decision.scale))
        cv2 = load_cv2()
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(
            ".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, decision.quality]
        )
        if not ok:
            raise RuntimeError("OpenCV JPEG encoding failed")
        return cast("npt.NDArray[np.uint8]", resized), buffer.tobytes()


class ThermalPolicy:
    """Continuous thermal throttling with the specified 70/78/85 C knees."""

    @staticmethod
    def evaluate(temp_c: float) -> ThermalDecision:
        if not math.isfinite(temp_c):
            raise ValueError("temperature must be finite")
        if temp_c <= 70:
            return ThermalDecision(1.0, 92)
        if temp_c <= 78:
            fraction = (temp_c - 70) / 8
            return ThermalDecision(1.0 - 0.25 * fraction, round(92 - 12 * fraction))
        if temp_c <= 85:
            fraction = (temp_c - 78) / 7
            return ThermalDecision(0.75 - 0.5 * fraction, round(80 - 45 * fraction))
        return ThermalDecision(0.25, 35)


class ThermalMonitor:
    """Read real sysfs temperature or an injected Celsius test callback."""

    def __init__(
        self,
        *,
        temp_reader: Callable[[], float] | None = None,
        thermal_path: str | Path = "/sys/class/thermal/thermal_zone0/temp",
        smoothing: float = 0.4,
    ) -> None:
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        self._thermal_path = Path(thermal_path)
        self._temp_reader = temp_reader
        self._smoothing = smoothing
        self._previous_c: float | None = None

    def _read_default_c(self) -> float:
        try:
            raw = self._thermal_path.read_text(encoding="ascii").strip()
            return int(raw) / 1000.0
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"cannot read thermal sensor {self._thermal_path}") from exc

    def sample(self) -> ThermalReading:
        reader = self._read_default_c if self._temp_reader is None else self._temp_reader
        raw_c = float(reader())
        if not math.isfinite(raw_c):
            raise ValueError("temperature reader returned a nonfinite value")
        smoothed_c = (
            raw_c
            if self._previous_c is None
            else self._smoothing * raw_c + (1 - self._smoothing) * self._previous_c
        )
        self._previous_c = smoothed_c
        return ThermalReading(raw_c, smoothed_c, ThermalPolicy.evaluate(smoothed_c))

    def apply(self, decision: AdaptationDecision) -> AdaptationDecision:
        reading = self.sample()
        return replace(
            decision,
            quality=min(decision.quality, reading.decision.quality_cap),
            target_fps=decision.target_fps * reading.decision.fps_scale,
            reason=f"{decision.reason}+thermal:{reading.smoothed_c:.2f}C",
        )
