"""Scenario C weak-network baseline blocking and reliable MTTR."""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from dataclasses import asdict

import numpy as np
import numpy.typing as npt
import zmq

from imagezmq._clock import monotonic_ns
from imagezmq.baseline import BaselineImageHub, BaselineImageSender
from imagezmq.chaos import ChaosConfig, ChaosProxy, HubOutageController
from imagezmq.protocol import Codec
from imagezmq.reliable import ReliableImageHub, ReliableImageSender
from scripts.benchmark_common import (
    BenchmarkConfig,
    ScenarioResult,
    allocate_endpoint,
    load_video_frames,
)


def _baseline_child(
    endpoint: str,
    image: npt.NDArray[np.uint8],
    gate: mp.synchronize.Event,
    outcomes: mp.queues.Queue,
) -> None:
    try:
        with BaselineImageSender(endpoint) as sender:
            sender.zmq_socket.setsockopt(zmq.LINGER, 0)
            sender.zmq_socket.setsockopt(zmq.RCVTIMEO, 5_000)
            sender.send_image("baseline-warmup", image)
            outcomes.put("warmup_ack")
            gate.wait(3)
            sender.send_image("baseline-outage", image)
            outcomes.put("second_ack")
    except BaseException as exc:
        outcomes.put(f"error:{type(exc).__name__}")


def _baseline_outage_probe(image: npt.NDArray[np.uint8]) -> dict[str, object]:
    endpoint = allocate_endpoint()
    context = mp.get_context("spawn")
    gate = context.Event()
    outcomes = context.Queue()
    process = context.Process(
        target=_baseline_child,
        args=(endpoint, image, gate, outcomes),
        daemon=False,
    )
    hub = BaselineImageHub(endpoint)
    hub.zmq_socket.setsockopt(zmq.RCVTIMEO, 5_000)
    started_ns = 0
    blocked = False
    try:
        process.start()
        item = hub.recv_image()
        assert item[0] == "baseline-warmup"
        hub.send_reply(b"OK")
        assert outcomes.get(timeout=3) == "warmup_ack"
        started_ns = monotonic_ns()
        hub.close()
        gate.set()
        watchdog_started = time.monotonic()
        process.join(1.0)
        watchdog_ms = (time.monotonic() - watchdog_started) * 1000
        blocked = process.is_alive()
        outcome = "blocked_during_outage" if blocked else "exited_before_watchdog"
        if blocked:
            process.terminate()
            process.join(2)
        remaining = 1.5 - (monotonic_ns() - started_ns) / 1e9
        if remaining > 0:
            time.sleep(remaining)
        return {
            "outcome": outcome,
            "blocked_during_outage": blocked,
            "watchdog_ms": watchdog_ms,
            "outage_start_ns": started_ns,
            "process_terminated": blocked,
        }
    finally:
        hub.close()
        gate.set()
        if process.is_alive():
            process.terminate()
        process.join(2)
        outcomes.close()
        outcomes.join_thread()


def _reliable_outage(image: npt.NDArray[np.uint8], config: ChaosConfig) -> dict[str, object]:
    with ChaosProxy(config) as proxy:
        stop_hub = threading.Event()
        restart_hub = threading.Event()
        hub_stopped = threading.Event()
        hub_ready = threading.Event()
        finish = threading.Event()
        errors: list[BaseException] = []
        timings = {"stopped_ns": 0, "restarted_ns": 0}

        def service() -> None:
            hub: ReliableImageHub | None = None
            try:
                hub = ReliableImageHub(
                    proxy.backend_url, bind=False, auto_reply=True, poll_quantum_ms=10
                )
                hub_ready.set()
                while not finish.is_set():
                    if stop_hub.is_set():
                        stop_hub.clear()
                        if hub is not None:
                            hub.close()
                            hub = None
                        timings["stopped_ns"] = monotonic_ns()
                        hub_stopped.set()
                    if restart_hub.is_set():
                        restart_hub.clear()
                        hub = ReliableImageHub(
                            proxy.backend_url,
                            bind=False,
                            auto_reply=True,
                            poll_quantum_ms=10,
                        )
                        timings["restarted_ns"] = monotonic_ns()
                        hub_ready.set()
                    if hub is not None:
                        hub.recv_image(timeout_ms=10)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if hub is not None:
                    hub.close()

        thread = threading.Thread(target=service, daemon=True)
        thread.start()
        if not hub_ready.wait(3):
            raise RuntimeError("Scenario C hub did not initialize")
        with ReliableImageSender(
            proxy.frontend_url,
            camera_id="scenario-c",
            codec=Codec.JPEG,
            jpeg_quality=75,
            ack_timeout_ms=250,
            heartbeat_interval_ms=100,
            liveness_timeout_ms=400,
            reconnect_initial_ms=50,
            reconnect_max_ms=200,
            poll_quantum_ms=10,
            seed=config.seed,
        ) as sender:
            warmup_ack = False
            warmup_deadline = time.monotonic() + 6
            while time.monotonic() < warmup_deadline:
                if sender.send_image("warmup", image, wait_for_ack=True).acknowledged:
                    warmup_ack = True
                    break
            if not warmup_ack:
                raise RuntimeError("Scenario C reliable warmup failed")
            hub_ready.clear()
            controller = HubOutageController(
                stop_callback=stop_hub.set,
                start_callback=restart_hub.set,
                duration_ms=1_500,
            )
            outage_started = controller.start()
            if not hub_stopped.wait(2):
                raise RuntimeError("Scenario C hub did not stop")
            during = sender.send_image("during-outage", image, wait_for_ack=True)
            if not hub_ready.wait(4) or not controller.wait(4):
                raise RuntimeError("Scenario C hub did not restart")
            deadline = time.monotonic() + 10
            first_ack_ns = 0
            attempts = 0
            while time.monotonic() < deadline:
                attempts += 1
                result = sender.send_image("recovery", image, wait_for_ack=True)
                if result.acknowledged:
                    first_ack_ns = monotonic_ns()
                    break
            if not first_ack_ns:
                raise RuntimeError("Scenario C reliable recovery failed")
            recovered_count = 0
            recovery_deadline = time.monotonic() + 2
            last_ack_ns = first_ack_ns
            while recovered_count < 10 and time.monotonic() < recovery_deadline:
                result = sender.send_image("post-recovery", image, wait_for_ack=True)
                if result.acknowledged:
                    recovered_count += 1
                    last_ack_ns = monotonic_ns()
            mttr_ms = (first_ack_ns - outage_started) / 1e6
            recovery_span_s = (last_ack_ns - first_ack_ns) / 1e9
            metrics: dict[str, object] = {
                "mttr_ms": mttr_ms,
                "actual_outage_ms": (timings["restarted_ns"] - timings["stopped_ns"]) / 1e6,
                "during_outage_acknowledged": during.acknowledged,
                "recovery_attempts": attempts,
                "post_recovery_acks": recovered_count,
                "post_recovery_fps": recovered_count / recovery_span_s if recovery_span_s else 0,
                "reconnects": sender.reconnect_count,
                "chaos_stats": asdict(proxy.stats()),
            }
        finish.set()
        restart_hub.set()
        thread.join(3)
        if thread.is_alive() or errors:
            raise RuntimeError(f"Scenario C service failed: {errors}")
        return metrics


def run_scenario_c(config: BenchmarkConfig) -> ScenarioResult:
    frame = np.ascontiguousarray(load_video_frames(1)[0][:32, :32])
    chaos = ChaosConfig(
        bandwidth_mbps=5,
        rtt_ms=30,
        jitter_ms=15,
        drop_probability=0.05,
        seed=config.seed,
    )
    baseline = _baseline_outage_probe(frame)
    reliable = _reliable_outage(frame, chaos)
    return ScenarioResult(
        "C",
        "passed",
        {
            "outage_ms": 1_500,
            "chaos": asdict(chaos),
            "variants": {"baseline": baseline, "reliable": reliable},
        },
        ["Baseline evidence is blocking during outage, not a claim of permanent REQ/REP deadlock."],
    )
