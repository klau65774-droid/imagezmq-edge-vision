"""Monotonic stage telemetry and NumPy/OpenCV image-quality metrics."""

import math
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from imagezmq._clock import monotonic_ns
from imagezmq._opencv import load_cv2

ImageArray: TypeAlias = npt.NDArray[np.generic]


@dataclass(frozen=True)
class FrameTimestamps:
    t_capture_ns: int
    t_encode_ns: int | None = None
    t_send_ns: int | None = None
    t_recv_ns: int | None = None
    t_decode_ns: int | None = None
    t_infer_ns: int | None = None

    def ordered(self) -> tuple[int | None, ...]:
        return (
            self.t_capture_ns,
            self.t_encode_ns,
            self.t_send_ns,
            self.t_recv_ns,
            self.t_decode_ns,
            self.t_infer_ns,
        )


_STAGE_NAMES = (
    "capture_to_encode",
    "encode_to_send",
    "send_to_recv",
    "recv_to_decode",
    "decode_to_infer",
)


def latency_percentiles_ms(values_ns: Iterable[int]) -> dict[str, float] | None:
    """Return linearly interpolated P50/P95/P99 in milliseconds."""
    values = list(values_ns)
    if not values:
        return None
    percentiles = np.percentile(np.asarray(values, dtype=np.float64), [50, 95, 99])
    return {
        "p50": float(percentiles[0]) / 1_000_000,
        "p95": float(percentiles[1]) / 1_000_000,
        "p99": float(percentiles[2]) / 1_000_000,
    }


class Telemetry:
    """Thread-safe in-process records with JSON-safe aggregate snapshots."""

    def __init__(self, *, clock_ns: Callable[[], int] = monotonic_ns) -> None:
        self._clock_ns = clock_ns
        self._started_ns = clock_ns()
        self._records: list[tuple[FrameTimestamps, int]] = []
        self._drops = 0
        self._reconnects = 0
        self._psnr: list[float] = []
        self._ssim: list[float] = []
        self._lock = threading.Lock()

    @staticmethod
    def _validate(timestamps: FrameTimestamps, wire_bytes: int) -> None:
        if wire_bytes < 0:
            raise ValueError("wire_bytes must be nonnegative")
        previous = timestamps.t_capture_ns
        for value in timestamps.ordered()[1:]:
            if value is None:
                continue
            if value < previous:
                raise ValueError("timestamps must be monotonic")
            previous = value

    def record(
        self,
        timestamps: FrameTimestamps,
        *,
        wire_bytes: int,
        psnr_db: float | None = None,
        ssim_value: float | None = None,
    ) -> None:
        self._validate(timestamps, wire_bytes)
        with self._lock:
            self._records.append((timestamps, wire_bytes))
            if psnr_db is not None:
                self._psnr.append(float(psnr_db))
            if ssim_value is not None:
                self._ssim.append(float(ssim_value))

    def mark_drop(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("drop count must be nonnegative")
        with self._lock:
            self._drops += count

    def mark_reconnect(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("reconnect count must be nonnegative")
        with self._lock:
            self._reconnects += count

    @staticmethod
    def _finite_or_none(value: float | None) -> float | None:
        return value if value is not None and math.isfinite(value) else None

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            records = list(self._records)
            drops = self._drops
            reconnects = self._reconnects
            psnr_values = list(self._psnr)
            ssim_values = list(self._ssim)
        elapsed_ns = max(0, self._clock_ns() - self._started_ns)
        elapsed_s = elapsed_ns / 1_000_000_000
        frame_count = len(records)
        total_bytes = sum(wire_bytes for _, wire_bytes in records)
        attempted = frame_count + drops

        stages: dict[str, object] = {}
        ordered = [record.ordered() for record, _ in records]
        for index, name in enumerate(_STAGE_NAMES):
            durations = [
                values[index + 1] - values[index]  # type: ignore[operator]
                for values in ordered
                if values[index] is not None and values[index + 1] is not None
            ]
            stages[name] = latency_percentiles_ms(durations)
        end_to_end: list[int] = []
        for values in ordered:
            available = [value for value in values if value is not None]
            if available:
                end_to_end.append(available[-1] - values[0])  # type: ignore[operator]
        stages["end_to_end"] = latency_percentiles_ms(end_to_end)

        psnr_mean = float(np.mean(psnr_values)) if psnr_values else None
        ssim_mean = float(np.mean(ssim_values)) if ssim_values else None
        return {
            "frames": frame_count,
            "drops": drops,
            "drop_rate": drops / attempted if attempted else 0.0,
            "reconnects": reconnects,
            "elapsed_s": elapsed_s,
            "effective_fps": frame_count / elapsed_s if elapsed_s else 0.0,
            "bandwidth_mbps": total_bytes * 8 / elapsed_s / 1_000_000 if elapsed_s else 0.0,
            "wire_bytes": total_bytes,
            "stages_ms": stages,
            "quality": {
                "psnr_db_mean": self._finite_or_none(psnr_mean),
                "ssim_mean": self._finite_or_none(ssim_mean),
            },
        }


def _validate_images(reference: ImageArray, test: ImageArray) -> tuple[np.dtype[np.generic], float]:
    if reference.shape != test.shape:
        raise ValueError(f"image shape mismatch: {reference.shape} != {test.shape}")
    if reference.dtype != test.dtype:
        raise ValueError(f"image dtype mismatch: {reference.dtype} != {test.dtype}")
    if reference.size == 0:
        raise ValueError("images must not be empty")
    ranges = {
        np.dtype(np.uint8): 255.0,
        np.dtype(np.uint16): 65535.0,
        np.dtype(np.float32): 1.0,
    }
    try:
        data_range = ranges[reference.dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported image dtype: {reference.dtype}") from exc
    return reference.dtype, data_range


def psnr(reference: ImageArray, test: ImageArray) -> float:
    """Peak signal-to-noise ratio using dtype-defined dynamic range."""
    _, data_range = _validate_images(reference, test)
    difference = reference.astype(np.float64) - test.astype(np.float64)
    mse = float(np.mean(np.square(difference)))
    return math.inf if mse == 0 else 20 * math.log10(data_range / math.sqrt(mse))


def _ssim_channel(
    reference: npt.NDArray[np.float64],
    test: npt.NDArray[np.float64],
    data_range: float,
) -> float:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    cv2 = load_cv2()
    mu_reference = cv2.GaussianBlur(reference, (11, 11), 1.5)
    mu_test = cv2.GaussianBlur(test, (11, 11), 1.5)
    mu_reference_sq = mu_reference * mu_reference
    mu_test_sq = mu_test * mu_test
    mu_product = mu_reference * mu_test
    sigma_reference = cv2.GaussianBlur(reference * reference, (11, 11), 1.5) - mu_reference_sq
    sigma_test = cv2.GaussianBlur(test * test, (11, 11), 1.5) - mu_test_sq
    sigma_product = cv2.GaussianBlur(reference * test, (11, 11), 1.5) - mu_product
    numerator = (2 * mu_product + c1) * (2 * sigma_product + c2)
    denominator = (mu_reference_sq + mu_test_sq + c1) * (sigma_reference + sigma_test + c2)
    return float(np.mean(numerator / denominator))


def ssim(reference: ImageArray, test: ImageArray) -> float:
    """Gaussian 11x11 SSIM, averaged across channels when present."""
    _, data_range = _validate_images(reference, test)
    if reference.ndim not in (2, 3):
        raise ValueError("SSIM requires a 2-D or 3-D image")
    reference_float = reference.astype(np.float64)
    test_float = test.astype(np.float64)
    if reference.ndim == 2:
        return _ssim_channel(reference_float, test_float, data_range)
    values = [
        _ssim_channel(
            reference_float[:, :, channel],
            test_float[:, :, channel],
            data_range,
        )
        for channel in range(reference.shape[2])
    ]
    return float(np.mean(values))
