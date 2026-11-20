"""Real hub-outage recovery and MTTR integration test."""

import threading
import time

import numpy as np
import pytest

from imagezmq._clock import monotonic_ns
from imagezmq.chaos import ChaosConfig, ChaosProxy, HubOutageController
from imagezmq.reliable import ReliableImageHub, ReliableImageSender


@pytest.mark.timeout(8)
def test_recovery_mttr() -> None:
    image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    with ChaosProxy(ChaosConfig(seed=11)) as proxy:
        stop_hub = threading.Event()
        restart_hub = threading.Event()
        hub_stopped = threading.Event()
        hub_ready = threading.Event()
        finish = threading.Event()
        errors: list[BaseException] = []

        def service() -> None:
            hub: ReliableImageHub | None = None
            try:
                hub = ReliableImageHub(
                    proxy.backend_url, bind=False, auto_reply=True, poll_quantum_ms=5
                )
                hub_ready.set()
                while not finish.is_set():
                    if stop_hub.is_set():
                        stop_hub.clear()
                        if hub is not None:
                            hub.close()
                            hub = None
                        hub_stopped.set()
                    if restart_hub.is_set():
                        restart_hub.clear()
                        hub = ReliableImageHub(
                            proxy.backend_url,
                            bind=False,
                            auto_reply=True,
                            poll_quantum_ms=5,
                        )
                        hub_ready.set()
                    if hub is not None:
                        hub.recv_image(timeout_ms=5)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if hub is not None:
                    hub.close()

        thread = threading.Thread(target=service, daemon=True)
        thread.start()
        assert hub_ready.wait(2)
        with ReliableImageSender(
            proxy.frontend_url,
            camera_id="recovery",
            ack_timeout_ms=80,
            heartbeat_interval_ms=50,
            liveness_timeout_ms=150,
            reconnect_initial_ms=20,
            reconnect_max_ms=80,
            poll_quantum_ms=5,
        ) as sender:
            warmup = None
            warmup_deadline = time.monotonic() + 2
            while time.monotonic() < warmup_deadline:
                candidate = sender.send_image("warmup", image, wait_for_ack=True)
                if candidate.acknowledged:
                    warmup = candidate
                    break
            assert warmup is not None
            hub_ready.clear()
            controller = HubOutageController(
                stop_callback=stop_hub.set,
                start_callback=restart_hub.set,
                duration_ms=250,
            )
            outage_started = controller.start()
            assert hub_stopped.wait(1)
            assert hub_ready.wait(2)
            assert controller.wait(2)
            deadline = time.monotonic() + 4
            recovered = None
            while time.monotonic() < deadline:
                result = sender.send_image("post-outage", image, wait_for_ack=True)
                if result.acknowledged:
                    recovered = result
                    break
                time.sleep(0.01)
            assert recovered is not None
            mttr_ms = (monotonic_ns() - outage_started) / 1_000_000
            assert 200 <= mttr_ms < 4_000
            assert sender.reconnect_count >= 1
        finish.set()
        restart_hub.set()
        thread.join(2)
        assert not thread.is_alive()
        if errors:
            raise errors[0]
