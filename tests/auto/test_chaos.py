"""Deterministic impairment and proxy lifecycle tests."""

import time

import numpy as np
import pytest
import zmq

from imagezmq.chaos import ChaosConfig, ChaosProxy, HubOutageController, ImpairmentModel
from imagezmq.protocol import encode_frame
from imagezmq.reliable import ReliableImageHub, ReliableImageSender


def _image() -> np.ndarray:
    return np.arange(36, dtype=np.uint8).reshape(3, 4, 3)


def test_same_seed_reproduces_drop_and_delay_sequences() -> None:
    config = ChaosConfig(bandwidth_mbps=5, rtt_ms=30, jitter_ms=15, drop_probability=0.2, seed=42)
    first = ImpairmentModel(config)
    second = ImpairmentModel(config)
    assert [first.should_drop() for _ in range(20)] == [
        second.should_drop() for _ in range(20)
    ]
    delays_a = [first.next_delay_ns() for _ in range(20)]
    delays_b = [second.next_delay_ns() for _ in range(20)]
    assert delays_a == delays_b
    assert all(7_500_000 <= delay <= 22_500_000 for delay in delays_a)


def test_chaos_config_and_oversize_message() -> None:
    with pytest.raises(ValueError):
        ChaosConfig(bandwidth_mbps=-1)
    with pytest.raises(ValueError):
        ChaosConfig(drop_probability=1.1)
    model = ImpairmentModel(ChaosConfig(bandwidth_mbps=1, burst_bytes=8))
    assert model.acquire(9, 0) is None
    wait_ns = model.acquire(8, 0)
    assert wait_ns is not None and wait_ns > 0


@pytest.mark.timeout(6)
def test_proxy_preserves_multi_camera_envelopes() -> None:
    with (
        ChaosProxy(ChaosConfig(seed=7)) as proxy,
        ReliableImageHub(proxy.backend_url, bind=False, auto_reply=True) as hub,
    ):
        senders = [
            ReliableImageSender(
                proxy.frontend_url,
                camera_id=f"proxy-{index}",
                heartbeat_interval_ms=50,
            )
            for index in range(3)
        ]
        try:
            deadline = time.monotonic() + 2.0
            while not all(sender.pong_count >= 1 for sender in senders):
                if time.monotonic() >= deadline:
                    pytest.fail("proxy/hub handshake timed out before sending frames")
                hub.recv_image(timeout_ms=10)
                for sender in senders:
                    sender.poll(5)
            for index, sender in enumerate(senders):
                result = sender.send_image(f"frame-{index}", _image())
                assert result.queued
            identities: set[str | None] = set()
            for _ in range(3):
                item = hub.recv_image(timeout_ms=2_000)
                assert item is not None
                identities.add(hub.last_camera_id)
            assert identities == {"proxy-0", "proxy-1", "proxy-2"}
        finally:
            for sender in senders:
                sender.close()


@pytest.mark.timeout(6)
def test_proxy_stop_with_pending_delayed_messages() -> None:
    proxy = ChaosProxy(ChaosConfig(bandwidth_mbps=0, rtt_ms=1_000, jitter_ms=0))
    proxy.start()
    context = zmq.Context()
    raw = context.socket(zmq.DEALER)
    raw.setsockopt(zmq.LINGER, 0)
    try:
        with ReliableImageHub(proxy.backend_url, bind=False):
            raw.connect(proxy.frontend_url)
            encoded = encode_frame(_image(), seq_id=1)
            raw.send_multipart([encoded.header, b"delayed", encoded.payload])
            deadline = time.monotonic() + 2
            while proxy.stats().delayed_messages < 1:
                if time.monotonic() >= deadline:
                    pytest.fail("proxy never scheduled the delayed frame")
                time.sleep(0.005)
            proxy.stop()
            assert proxy.stats().forwarded_messages == 0
    finally:
        raw.close()
        context.term()
        proxy.stop()


def test_outage_controller_orders_callbacks_and_tracks_start() -> None:
    events: list[tuple[str, int]] = []
    controller = HubOutageController(
        stop_callback=lambda: events.append(("stop", time.monotonic_ns())),
        start_callback=lambda: events.append(("start", time.monotonic_ns())),
        duration_ms=60,
    )
    started = controller.start()
    assert controller.outage_started_ns == started
    assert controller.wait(1)
    assert [name for name, _ in events] == ["stop", "start"]
    assert events[1][1] - events[0][1] >= 50_000_000
