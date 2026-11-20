"""Hand-computable telemetry and image-fidelity tests."""

import json
import math
import threading

import numpy as np
import pytest

from imagezmq.telemetry import (
    FrameTimestamps,
    Telemetry,
    latency_percentiles_ms,
    psnr,
    ssim,
)

MS = 1_000_000


def _timestamps(offset_ms: int) -> FrameTimestamps:
    return FrameTimestamps(
        t_capture_ns=0,
        t_encode_ns=offset_ms * MS,
        t_send_ns=(offset_ms + 2) * MS,
        t_recv_ns=(offset_ms + 6) * MS,
        t_decode_ns=(offset_ms + 7) * MS,
        t_infer_ns=(offset_ms + 15) * MS,
    )


def test_latency_percentiles_use_linear_interpolation() -> None:
    result = latency_percentiles_ms([1 * MS, 2 * MS, 3 * MS])
    assert result["p50"] == pytest.approx(2)
    assert result["p95"] == pytest.approx(2.9)
    assert result["p99"] == pytest.approx(2.98)


def test_snapshot_computes_stages_throughput_and_counters() -> None:
    now = [0]
    telemetry = Telemetry(clock_ns=lambda: now[0] * MS)
    for offset in (1, 2, 3):
        telemetry.record(_timestamps(offset), wire_bytes=125_000)
    telemetry.mark_drop()
    telemetry.mark_reconnect()
    telemetry.mark_reconnect()
    now[0] = 1_000
    snapshot = telemetry.snapshot()

    assert snapshot["frames"] == 3
    assert snapshot["drops"] == 1
    assert snapshot["drop_rate"] == pytest.approx(0.25)
    assert snapshot["reconnects"] == 2
    assert snapshot["effective_fps"] == pytest.approx(3)
    assert snapshot["bandwidth_mbps"] == pytest.approx(3)
    stages = snapshot["stages_ms"]
    assert stages["capture_to_encode"]["p50"] == pytest.approx(2)
    assert stages["capture_to_encode"]["p95"] == pytest.approx(2.9)
    assert stages["encode_to_send"]["p50"] == pytest.approx(2)
    assert stages["send_to_recv"]["p50"] == pytest.approx(4)
    assert stages["recv_to_decode"]["p50"] == pytest.approx(1)
    assert stages["decode_to_infer"]["p50"] == pytest.approx(8)
    assert stages["end_to_end"]["p50"] == pytest.approx(17)
    json.dumps(snapshot, allow_nan=False)


def test_missing_stage_is_null_not_zero() -> None:
    telemetry = Telemetry(clock_ns=lambda: 10 * MS)
    telemetry.record(
        FrameTimestamps(t_capture_ns=0, t_encode_ns=MS, t_send_ns=2 * MS),
        wire_bytes=10,
    )
    stages = telemetry.snapshot()["stages_ms"]
    assert stages["send_to_recv"] is None
    assert stages["decode_to_infer"] is None
    assert stages["end_to_end"]["p50"] == pytest.approx(2)


def test_nonmonotonic_timestamps_are_rejected() -> None:
    telemetry = Telemetry()
    with pytest.raises(ValueError, match="monotonic"):
        telemetry.record(
            FrameTimestamps(t_capture_ns=10, t_encode_ns=9),
            wire_bytes=1,
        )


def test_quality_metrics_are_json_safe_when_infinite() -> None:
    telemetry = Telemetry()
    telemetry.record(FrameTimestamps(t_capture_ns=1), wire_bytes=1, psnr_db=math.inf)
    snapshot = telemetry.snapshot()
    assert snapshot["quality"]["psnr_db_mean"] is None
    json.dumps(snapshot, allow_nan=False)


def test_concurrent_recording_preserves_count() -> None:
    telemetry = Telemetry()

    def record() -> None:
        for _ in range(100):
            telemetry.record(FrameTimestamps(t_capture_ns=1), wire_bytes=1)

    threads = [threading.Thread(target=record) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
    assert telemetry.snapshot()["frames"] == 400


def test_psnr_has_hand_checked_value_and_identity() -> None:
    reference = np.zeros((16, 16, 3), dtype=np.uint8)
    changed = np.ones_like(reference)
    assert math.isinf(psnr(reference, reference))
    assert psnr(reference, changed) == pytest.approx(20 * math.log10(255))


def test_ssim_identity_and_shape_validation() -> None:
    image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    assert ssim(image, image) == pytest.approx(1)
    with pytest.raises(ValueError, match="shape"):
        ssim(image, image[:8])


def test_quality_rejects_empty_and_mismatched_dtype() -> None:
    with pytest.raises(ValueError, match="empty"):
        psnr(np.array([], dtype=np.uint8), np.array([], dtype=np.uint8))
    with pytest.raises(ValueError, match="dtype"):
        ssim(
            np.zeros((4, 4), dtype=np.uint8),
            np.zeros((4, 4), dtype=np.float32),
        )
