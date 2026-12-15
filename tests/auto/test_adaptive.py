"""Deterministic ABR and Raspberry Pi thermal-policy tests."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from imagezmq.adaptive import (
    AdaptiveBitrateController,
    ThermalMonitor,
    ThermalPolicy,
)


def test_abr_initial_decision_and_ewma() -> None:
    controller = AdaptiveBitrateController()
    initial = controller.update()
    assert (initial.quality, initial.scale, initial.target_fps) == (85, 1.0, 30.0)
    measured = controller.update(rtt_ms=100, throughput_mbps=10)
    assert measured.rtt_ewma_ms == pytest.approx(100)
    assert measured.throughput_ewma_mbps == pytest.approx(10)
    measured = controller.update(rtt_ms=50, throughput_mbps=10)
    assert measured.rtt_ewma_ms == pytest.approx(90)


def test_abr_congestion_drops_quality_and_fps() -> None:
    controller = AdaptiveBitrateController()
    decision = controller.update(rtt_ms=200, throughput_mbps=1, congested=True)
    assert decision.quality == 80
    assert decision.target_fps == 27
    assert decision.reason == "congested"


def test_abr_recovery_requires_five_healthy_samples() -> None:
    controller = AdaptiveBitrateController()
    controller.update(congested=True)
    decisions = [
        controller.update(rtt_ms=50, throughput_mbps=10)
        for _ in range(5)
    ]
    assert decisions[-2].quality == 80
    assert decisions[-1].quality == 82
    assert decisions[-1].target_fps == 28
    assert decisions[-1].reason == "recover"


def test_abr_downscales_only_after_quality_reaches_minimum() -> None:
    controller = AdaptiveBitrateController()
    decisions = [controller.update(congested=True) for _ in range(12)]
    assert decisions[9].quality == 35
    assert decisions[9].scale == 1.0
    assert decisions[-1].scale == pytest.approx(0.9)
    assert decisions[-1].target_fps == 5


def test_abr_recovers_scale_before_quality() -> None:
    controller = AdaptiveBitrateController()
    for _ in range(12):
        controller.update(congested=True)
    for _ in range(5):
        decision = controller.update(rtt_ms=40, throughput_mbps=10)
    assert decision.scale == pytest.approx(0.95)
    assert decision.quality == 35


def test_abr_all_outputs_are_clamped() -> None:
    controller = AdaptiveBitrateController()
    for _ in range(100):
        decision = controller.update(congested=True)
    assert decision.quality == 35
    assert decision.scale == 0.5
    assert decision.target_fps == 5


def test_encode_jpeg_uses_actual_decision() -> None:
    controller = AdaptiveBitrateController()
    image = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    decision = controller.update()
    resized, encoded = controller.encode_jpeg(
        image,
        type(decision)(**{**decision.__dict__, "scale": 0.5, "quality": 70}),
    )
    assert resized.shape == (10, 15, 3)
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == resized.shape
    with pytest.raises(ValueError, match="3-channel"):
        controller.encode_jpeg(np.zeros((4, 4, 4), dtype=np.uint8), decision)


@pytest.mark.parametrize(
    ("temperature", "fps_scale", "quality_cap"),
    [
        (55, 1.0, 92),
        (70, 1.0, 92),
        (74, 0.875, 86),
        (78, 0.75, 80),
        (82, 0.75 + (0.25 - 0.75) * 4 / 7, 54),
        (85, 0.25, 35),
        (90, 0.25, 35),
    ],
)
def test_thermal_threshold_interpolation(
    temperature: float,
    fps_scale: float,
    quality_cap: int,
) -> None:
    decision = ThermalPolicy.evaluate(temperature)
    assert decision.fps_scale == pytest.approx(fps_scale)
    assert decision.quality_cap == quality_cap


def test_thermal_monitor_uses_celsius_injection_and_smoothing() -> None:
    readings = iter([55.0, 82.0, 65.0])
    monitor = ThermalMonitor(temp_reader=lambda: next(readings))
    first = monitor.sample()
    second = monitor.sample()
    third = monitor.sample()
    assert first.raw_c == first.smoothed_c == 55
    assert second.smoothed_c == pytest.approx(65.8)
    assert third.smoothed_c == pytest.approx(65.48)


def test_thermal_default_reader_converts_millicelsius(tmp_path: Path) -> None:
    sensor = tmp_path / "temp"
    sensor.write_text("55000\n", encoding="ascii")
    monitor = ThermalMonitor(thermal_path=sensor)
    assert monitor.sample().raw_c == 55


def test_thermal_apply_caps_abr_without_mutating_it() -> None:
    controller = AdaptiveBitrateController()
    original = controller.update()
    monitor = ThermalMonitor(temp_reader=lambda: 85.0)
    adjusted = monitor.apply(original)
    assert adjusted.quality == 35
    assert adjusted.target_fps == pytest.approx(7.5)
    assert original.quality == 85
    assert original.target_fps == 30
