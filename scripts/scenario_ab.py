"""Scenario A wire efficiency and Scenario B oversubscription measurements."""

import json
import math
import queue
import threading
import time
from dataclasses import asdict
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
import zmq

from imagezmq._clock import monotonic_ns
from imagezmq.adaptive import AdaptiveBitrateController
from imagezmq.baseline import BaselineImageHub, BaselineImageSender
from imagezmq.buffer import BufferClosed, LatestFrameRingBuffer
from imagezmq.chaos import ChaosConfig, ChaosProxy
from imagezmq.protocol import HEADER_SIZE, Codec
from imagezmq.reliable import ReliableImageHub, ReliableImageSender
from imagezmq.telemetry import latency_percentiles_ms, psnr, ssim
from scripts.benchmark_common import (
    BenchmarkConfig,
    ScenarioResult,
    allocate_endpoint,
    load_video_frames,
)

Image = npt.NDArray[np.uint8]


def _finite_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _decoded_jpeg(payload: bytes) -> Image:
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("benchmark received invalid JPEG")
    return cast("Image", image)


def _variant_metrics(
    frames: list[Image],
    elapsed_ns: int,
    wire_bytes: int,
    payload_bytes: int,
    header_bytes: int,
    psnr_values: list[float],
    ssim_values: list[float],
    **extra: object,
) -> dict[str, object]:
    raw_bytes = sum(frame.nbytes for frame in frames)
    elapsed_s = elapsed_ns / 1e9
    metrics: dict[str, object] = {
        "frames": len(frames),
        "wire_bytes": wire_bytes,
        "payload_bytes": payload_bytes,
        "avg_header_bytes": header_bytes / len(frames) if frames else 0,
        "compression_ratio": raw_bytes / payload_bytes if payload_bytes else 0,
        "mbps": wire_bytes * 8 / elapsed_s / 1e6 if elapsed_s else 0,
        "fps": len(frames) / elapsed_s if elapsed_s else 0,
        "psnr_db": _finite_mean(psnr_values),
        "ssim": _finite_mean(ssim_values),
    }
    metrics.update(extra)
    return metrics


def _baseline_a(frames: list[Image], *, jpeg: bool) -> dict[str, object]:
    endpoint = allocate_endpoint()
    errors: list[BaseException] = []
    psnr_values: list[float] = []
    ssim_values: list[float] = []

    def receive() -> None:
        try:
            with BaselineImageHub(endpoint) as hub:
                hub.zmq_socket.setsockopt(zmq.RCVTIMEO, 5_000)
                for reference in frames:
                    if jpeg:
                        _, payload = hub.recv_jpg()
                        decoded = _decoded_jpeg(bytes(payload))
                    else:
                        _, decoded = hub.recv_image()
                    psnr_values.append(psnr(reference, decoded))
                    ssim_values.append(ssim(reference, decoded))
                    hub.send_reply(b"OK")
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=receive, daemon=True)
    thread.start()
    sender = BaselineImageSender(endpoint)
    sender.zmq_socket.setsockopt(zmq.LINGER, 0)
    sender.zmq_socket.setsockopt(zmq.RCVTIMEO, 5_000)
    wire_bytes = payload_bytes = header_bytes = 0
    started = monotonic_ns()
    try:
        for index, frame in enumerate(frames):
            msg = f"camera-a:{index}"
            if jpeg:
                ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError("baseline JPEG encoding failed")
                payload = buffer.tobytes()
                sender.send_jpg(msg, payload)
                metadata = {"msg": msg}
            else:
                sender.send_image(msg, frame)
                payload = frame.tobytes()
                metadata = {"msg": msg, "dtype": str(frame.dtype), "shape": frame.shape}
            current_header_bytes = len(json.dumps(metadata).encode("utf-8"))
            header_bytes += current_header_bytes
            payload_bytes += len(payload)
            wire_bytes += len(payload) + current_header_bytes
    finally:
        elapsed = monotonic_ns() - started
        sender.close()
        thread.join(8)
    if thread.is_alive():
        raise RuntimeError("baseline Scenario A receiver did not stop")
    if errors:
        raise RuntimeError("baseline Scenario A failed") from errors[0]
    return _variant_metrics(
        frames,
        elapsed,
        wire_bytes,
        payload_bytes,
        header_bytes,
        psnr_values,
        ssim_values,
        jpeg_quality=90 if jpeg else None,
    )


def _reliable_a(
    frames: list[Image],
    *,
    codec: Codec,
) -> dict[str, object]:
    endpoint = allocate_endpoint()
    errors: list[BaseException] = []
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    wire_sizes: list[int] = []
    payload_sizes: list[int] = []

    def receive() -> None:
        try:
            with ReliableImageHub(endpoint, auto_reply=True) as hub:
                for reference in frames:
                    item = hub.recv_image(timeout_ms=5_000)
                    if item is None:
                        raise RuntimeError("reliable Scenario A receive timeout")
                    msg, decoded = item
                    assert hub.last_metadata is not None
                    payload_sizes.append(hub.last_metadata.payload_len)
                    wire_sizes.append(
                        HEADER_SIZE + len(msg.encode("utf-8")) + hub.last_metadata.payload_len
                    )
                    psnr_values.append(psnr(reference, decoded))
                    ssim_values.append(ssim(reference, decoded))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=receive, daemon=True)
    thread.start()
    started = monotonic_ns()
    with ReliableImageSender(
        endpoint,
        camera_id="camera-a",
        codec=codec,
        jpeg_quality=90,
        ack_timeout_ms=5_000,
    ) as sender:
        for index, frame in enumerate(frames):
            result = sender.send_image(f"camera-a:{index}", frame, wait_for_ack=True)
            if not result.acknowledged:
                raise RuntimeError(f"reliable Scenario A ACK failure: {result.status}")
    elapsed = monotonic_ns() - started
    thread.join(8)
    if thread.is_alive():
        raise RuntimeError("reliable Scenario A receiver did not stop")
    if errors:
        raise RuntimeError("reliable Scenario A failed") from errors[0]
    return _variant_metrics(
        frames,
        elapsed,
        sum(wire_sizes),
        sum(payload_sizes),
        HEADER_SIZE * len(frames),
        psnr_values,
        ssim_values,
        jpeg_quality=90 if codec == Codec.JPEG else None,
    )


def _abr_a(frames: list[Image], seed: int) -> dict[str, object]:
    config = ChaosConfig(
        bandwidth_mbps=12,
        rtt_ms=30,
        jitter_ms=5,
        drop_probability=0,
        seed=seed,
    )
    references: list[Image | None] = [None] * len(frames)
    errors: list[BaseException] = []
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    wire_sizes: list[int] = []
    payload_sizes: list[int] = []
    qualities: list[int] = []
    scales: list[float] = []
    target_fps: list[float] = []
    with ChaosProxy(config) as proxy:
        def receive() -> None:
            try:
                with ReliableImageHub(proxy.backend_url, bind=False, auto_reply=True) as hub:
                    for index in range(len(frames)):
                        item = hub.recv_image(timeout_ms=8_000)
                        if item is None:
                            raise RuntimeError("ABR receive timeout")
                        reference = references[index]
                        if reference is None:
                            raise RuntimeError("ABR reference was not published")
                        psnr_values.append(psnr(reference, item[1]))
                        ssim_values.append(ssim(reference, item[1]))
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=receive, daemon=True)
        thread.start()
        controller = AdaptiveBitrateController(target_throughput_mbps=20)
        previous_rtt_ms: float | None = None
        previous_mbps: float | None = None
        started = monotonic_ns()
        with ReliableImageSender(
            proxy.frontend_url,
            camera_id="camera-abr",
            ack_timeout_ms=8_000,
        ) as sender:
            for index, frame in enumerate(frames):
                decision = controller.update(
                    rtt_ms=previous_rtt_ms,
                    throughput_mbps=previous_mbps,
                )
                reference, payload = controller.encode_jpeg(frame, decision)
                references[index] = reference
                msg = f"camera-abr:{index}"
                result = sender.send_jpg(
                    msg,
                    payload,
                    shape=cast("tuple[int, int, int]", tuple(reference.shape)),
                    wait_for_ack=True,
                )
                if not result.acknowledged:
                    raise RuntimeError(f"ABR ACK failure: {result.status}")
                rtt_ns = result.rtt_ns or 0
                wire = HEADER_SIZE + len(msg.encode("utf-8")) + len(payload)
                wire_sizes.append(wire)
                payload_sizes.append(len(payload))
                qualities.append(decision.quality)
                scales.append(decision.scale)
                target_fps.append(decision.target_fps)
                previous_rtt_ms = rtt_ns / 1e6
                previous_mbps = wire * 8 / (rtt_ns / 1e9) / 1e6 if rtt_ns else 0
        elapsed = monotonic_ns() - started
        thread.join(10)
    if thread.is_alive():
        raise RuntimeError("ABR receiver did not stop")
    if errors:
        raise RuntimeError("ABR Scenario A failed") from errors[0]
    return _variant_metrics(
        frames,
        elapsed,
        sum(wire_sizes),
        sum(payload_sizes),
        HEADER_SIZE * len(frames),
        psnr_values,
        ssim_values,
        quality_min=min(qualities),
        quality_max=max(qualities),
        scale_min=min(scales),
        scale_max=max(scales),
        target_fps_min=min(target_fps),
        target_fps_max=max(target_fps),
        chaos=asdict(config),
    )


def run_scenario_a(config: BenchmarkConfig) -> ScenarioResult:
    """Measure baseline/reliable RAW, fixed JPEG, and measured-feedback ABR."""
    frames = load_video_frames(config.frames_a)
    variants = {
        "baseline_raw": _baseline_a(frames, jpeg=False),
        "baseline_jpeg": _baseline_a(frames, jpeg=True),
        "reliable_raw": _reliable_a(frames, codec=Codec.RAW),
        "reliable_jpeg": _reliable_a(frames, codec=Codec.JPEG),
        "reliable_abr": _abr_a(frames, config.seed),
    }
    return ScenarioResult(
        "A",
        "passed",
        {
            "frames": len(frames),
            "source": "datasets/vtest.avi",
            "header_bytes_izq2": HEADER_SIZE,
            "variants": variants,
        },
        ["Baseline JSON header bytes are reconstructed with the same ordered json.dumps metadata."],
    )


def _latency_fields(latencies: list[int]) -> dict[str, object]:
    percentiles = latency_percentiles_ms(latencies) or {"p50": 0, "p95": 0, "p99": 0}
    return {
        "latency_p50_ms": percentiles["p50"],
        "latency_p95_ms": percentiles["p95"],
        "latency_p99_ms": percentiles["p99"],
        "freshness_ms": latencies[-1] / 1e6 if latencies else None,
    }


def _run_baseline_b(frames: list[Image], duration: float) -> dict[str, object]:
    endpoint = allocate_endpoint()
    captures: dict[int, int] = {}
    handoff: queue.Queue[tuple[int, Image]] = queue.Queue()
    producer_done = threading.Event()
    high_water = 0
    high_lock = threading.Lock()
    errors: list[BaseException] = []

    def receive() -> None:
        nonlocal high_water
        try:
            with BaselineImageHub(endpoint) as hub:
                hub.zmq_socket.setsockopt(zmq.RCVTIMEO, 50)
                while not producer_done.is_set() or not handoff.empty():
                    try:
                        msg, image = hub.recv_image()
                    except zmq.Again:
                        if producer_done.is_set():
                            break
                        continue
                    seq = int(msg.rsplit(":", 1)[1])
                    handoff.put((seq, image))
                    with high_lock:
                        high_water = max(high_water, handoff.qsize())
                    hub.send_reply(b"OK")
        except BaseException as exc:
            errors.append(exc)
        finally:
            producer_done.set()

    def produce() -> None:
        try:
            with BaselineImageSender(endpoint) as sender:
                sender.zmq_socket.setsockopt(zmq.LINGER, 0)
                sender.zmq_socket.setsockopt(zmq.RCVTIMEO, 5_000)
                started = time.monotonic()
                next_frame = started
                seq = 0
                while time.monotonic() - started < duration:
                    captures[seq] = monotonic_ns()
                    sender.send_image(f"baseline:{seq}", frames[seq % len(frames)])
                    seq += 1
                    next_frame += 1 / 30
                    time.sleep(max(0, next_frame - time.monotonic()))
                captures[-1] = seq
        except BaseException as exc:
            errors.append(exc)
        finally:
            producer_done.set()

    receiver = threading.Thread(target=receive, daemon=True)
    producer = threading.Thread(target=produce, daemon=True)
    receiver.start()
    producer.start()
    latencies: list[int] = []
    consumer_started = time.monotonic()
    next_consume = consumer_started
    while time.monotonic() - consumer_started < duration:
        try:
            seq, _ = handoff.get(timeout=0.05)
            latencies.append(monotonic_ns() - captures[seq])
        except queue.Empty:
            pass
        next_consume += 0.1
        time.sleep(max(0, next_consume - time.monotonic()))
    producer.join(6)
    producer_done.set()
    receiver.join(6)
    while True:
        try:
            seq, _ = handoff.get_nowait()
            latencies.append(monotonic_ns() - captures[seq])
        except queue.Empty:
            break
    if producer.is_alive() or receiver.is_alive() or errors:
        raise RuntimeError(f"baseline Scenario B failed: {errors}")
    produced = captures.get(-1, 0)
    metrics: dict[str, object] = {
        "produced": produced,
        "delivered": len(latencies),
        "dropped": 0,
        "queue_high_water": high_water,
        "handoff_bound": "unbounded",
    }
    metrics.update(_latency_fields(latencies))
    return metrics


def _run_reliable_b(frames: list[Image], duration: float) -> dict[str, object]:
    endpoint = allocate_endpoint()
    captures: dict[int, int] = {}
    ring = LatestFrameRingBuffer[tuple[int, Image]](4, policy="drop_oldest")
    producer_done = threading.Event()
    high_water = 0
    send_drops = 0
    errors: list[BaseException] = []

    def receive() -> None:
        nonlocal high_water
        try:
            with ReliableImageHub(endpoint, auto_reply=True) as hub:
                while not producer_done.is_set():
                    item = hub.recv_image(timeout_ms=50)
                    if item is None:
                        continue
                    seq = int(item[0].rsplit(":", 1)[1])
                    ring.put((seq, item[1]))
                    high_water = max(high_water, ring.qsize())
        except BaseException as exc:
            errors.append(exc)
        finally:
            ring.close()

    def produce() -> None:
        nonlocal send_drops
        try:
            with ReliableImageSender(endpoint, max_inflight=4, ack_timeout_ms=20) as sender:
                started = time.monotonic()
                next_frame = started
                seq = 0
                while time.monotonic() - started < duration:
                    captures[seq] = monotonic_ns()
                    result = sender.send_image(f"reliable:{seq}", frames[seq % len(frames)])
                    send_drops += int(result.dropped)
                    seq += 1
                    next_frame += 1 / 30
                    time.sleep(max(0, next_frame - time.monotonic()))
                captures[-1] = seq
        except BaseException as exc:
            errors.append(exc)
        finally:
            producer_done.set()

    receiver = threading.Thread(target=receive, daemon=True)
    producer = threading.Thread(target=produce, daemon=True)
    receiver.start()
    producer.start()
    latencies: list[int] = []
    consumer_started = time.monotonic()
    next_consume = consumer_started
    while time.monotonic() - consumer_started < duration:
        try:
            seq, _ = ring.get(timeout=0.05)
            latencies.append(monotonic_ns() - captures[seq])
        except (queue.Empty, BufferClosed):
            pass
        next_consume += 0.1
        time.sleep(max(0, next_consume - time.monotonic()))
    producer.join(6)
    producer_done.set()
    receiver.join(6)
    while not ring.empty():
        seq, _ = ring.get()
        latencies.append(monotonic_ns() - captures[seq])
    if producer.is_alive() or receiver.is_alive() or errors:
        raise RuntimeError(f"reliable Scenario B failed: {errors}")
    produced = captures.get(-1, 0)
    metrics: dict[str, object] = {
        "produced": produced,
        "delivered": len(latencies),
        "dropped": ring.dropped + send_drops,
        "queue_high_water": high_water,
        "handoff_bound": 4,
    }
    metrics.update(_latency_fields(latencies))
    return metrics


def run_scenario_b(config: BenchmarkConfig) -> ScenarioResult:
    """Compare unbounded and capacity-four handoffs under 30 to 10 FPS load."""
    count = max(1, math.ceil(config.duration_b * 30) + 2)
    frames = load_video_frames(count, resize=(384, 288))
    variants = {
        "baseline": _run_baseline_b(frames, config.duration_b),
        "reliable": _run_reliable_b(frames, config.duration_b),
    }
    return ScenarioResult(
        "B",
        "passed",
        {
            "duration_s": config.duration_b,
            "producer_fps": 30,
            "consumer_fps": 10,
            "frame_shape": list(frames[0].shape),
            "variants": variants,
        },
        [
            "The measured unbounded queue is the Python handoff, "
            "not an infinite ZeroMQ socket queue."
        ],
    )
