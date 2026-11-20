"""Scenario D three-camera transport, real ONNX, and simulated Pi thermals."""

import queue
import threading
import time
from typing import cast

import numpy as np
import numpy.typing as npt

from imagezmq._clock import monotonic_ns
from imagezmq.adaptive import AdaptationDecision, AdaptiveBitrateController, ThermalMonitor
from imagezmq.inference import ONNXInferenceWorker
from imagezmq.protocol import HEADER_SIZE
from imagezmq.reliable import ReliableImageHub, ReliableImageSender
from imagezmq.sources import FrameSource, ImageDirFrameSource, VideoFileFrameSource
from imagezmq.telemetry import FrameTimestamps, Telemetry
from scripts.benchmark_common import (
    BenchmarkConfig,
    ScenarioResult,
    allocate_endpoint,
    load_video_frames,
)

Image = npt.NDArray[np.uint8]


def _sender(
    endpoint: str,
    camera_id: str,
    source: FrameSource,
    frames: int,
    done: threading.Event,
    stats: dict[str, dict[str, int]],
    thermal_samples: list[dict[str, object]],
    errors: list[BaseException],
) -> None:
    try:
        temperature = [55.0]
        monitor = ThermalMonitor(temp_reader=lambda: temperature[0])
        with source, ReliableImageSender(
            endpoint,
            camera_id=camera_id,
            max_inflight=4,
            ack_timeout_ms=30,
            poll_quantum_ms=5,
        ) as sender:
            queued = dropped = 0
            next_frame = time.monotonic()
            first_end = frames // 3
            second_end = 2 * frames // 3
            for seq_id in range(frames):
                if seq_id < first_end:
                    temperature[0] = 55.0
                elif seq_id < second_end:
                    temperature[0] = 82.0
                else:
                    temperature[0] = 65.0
                reading = monitor.sample()
                decision = AdaptationDecision(
                    quality=min(85, reading.decision.quality_cap),
                    scale=1.0,
                    target_fps=20 * reading.decision.fps_scale,
                    rtt_ewma_ms=None,
                    throughput_ewma_mbps=None,
                    reason="thermal-simulation",
                )
                image = source.read()
                if image is None:
                    raise RuntimeError(f"{camera_id} produced no frame")
                capture_ns = monotonic_ns()
                reference, payload = AdaptiveBitrateController.encode_jpeg(
                    cast("Image", image), decision
                )
                msg = f"{camera_id}:{seq_id}"
                result = sender.send_jpg(
                    msg,
                    payload,
                    shape=cast("tuple[int, int, int]", tuple(reference.shape)),
                    t_capture_ns=capture_ns,
                )
                queued += int(result.queued)
                dropped += int(result.dropped)
                thermal_samples.append(
                    {
                        "camera_id": camera_id,
                        "seq_id": seq_id,
                        "raw_c": reading.raw_c,
                        "smoothed_c": reading.smoothed_c,
                        "quality": decision.quality,
                        "target_fps": decision.target_fps,
                    }
                )
                next_frame += 1 / max(1, decision.target_fps)
                time.sleep(max(0, next_frame - time.monotonic()))
            stats[camera_id] = {"queued": queued, "dropped": dropped}
    except BaseException as exc:
        errors.append(exc)
    finally:
        done.set()


def _inference_microbenchmark(
    frames: list[Image],
    *,
    threads: int,
    skip: int,
) -> dict[str, object]:
    worker = ONNXInferenceWorker(
        "datasets/mobilenetv2-12.onnx",
        intra_op_num_threads=threads,
        infer_every_n=skip,
        warmup_frames=5,
        capacity=4,
    )
    worker.start(warmup_frame=frames[0])
    reused = 0
    fresh_latencies: list[int] = []
    started = monotonic_ns()
    try:
        for seq_id, frame in enumerate(frames):
            worker.submit(
                frame,
                seq_id=seq_id,
                timestamps=FrameTimestamps(t_capture_ns=monotonic_ns()),
            )
            result = worker.get_result(timeout=10)
            reused += int(result.reused)
            if not result.reused:
                fresh_latencies.append(result.inference_ns)
    finally:
        elapsed = monotonic_ns() - started
        worker.close()
    return {
        "frames": len(frames),
        "threads": threads,
        "infer_every_n": skip,
        "fps": len(frames) / (elapsed / 1e9),
        "reused": reused,
        "fresh_inferences": len(fresh_latencies),
        "mean_fresh_inference_ms": float(np.mean(fresh_latencies)) / 1e6,
    }


def run_scenario_d(config: BenchmarkConfig) -> ScenarioResult:
    endpoint = allocate_endpoint()
    warmup_frame = load_video_frames(1)[0]
    worker = ONNXInferenceWorker(
        "datasets/mobilenetv2-12.onnx",
        intra_op_num_threads=1,
        capacity=4,
        warmup_frames=5,
    )
    worker.start(warmup_frame=warmup_frame)
    telemetry = Telemetry()
    sender_stats: dict[str, dict[str, int]] = {}
    thermal_samples: list[dict[str, object]] = []
    errors: list[BaseException] = []
    done_events = [threading.Event() for _ in range(3)]
    received = submitted = 0
    result_keys: dict[int, tuple[str, int]] = {}
    wire_sizes: dict[int, int] = {}
    with ReliableImageHub(endpoint, auto_reply=True, poll_quantum_ms=5) as hub:
        sources: list[tuple[str, FrameSource]] = [
            ("video-a", VideoFileFrameSource("datasets/vtest.avi", start_frame=0, loop=True)),
            ("video-b", VideoFileFrameSource("datasets/vtest.avi", start_frame=200, loop=True)),
            ("hagrid", ImageDirFrameSource("datasets/hagrid_sample", loop=True)),
        ]
        threads = [
            threading.Thread(
                target=_sender,
                args=(
                    endpoint,
                    camera_id,
                    source,
                    config.frames_d,
                    done_events[index],
                    sender_stats,
                    thermal_samples,
                    errors,
                ),
                daemon=True,
            )
            for index, (camera_id, source) in enumerate(sources)
        ]
        for thread in threads:
            thread.start()
        idle_after_done = 0
        while True:
            item = hub.recv_image(timeout_ms=50)
            if item is None:
                if all(event.is_set() for event in done_events):
                    idle_after_done += 1
                    if idle_after_done >= 3:
                        break
                continue
            idle_after_done = 0
            msg, image = item
            metadata = hub.last_metadata
            if metadata is None:
                raise RuntimeError("Scenario D frame has no metadata")
            camera_id = hub.last_camera_id or "unknown"
            timestamps = FrameTimestamps(
                t_capture_ns=metadata.t_capture_ns,
                t_encode_ns=metadata.t_encode_ns,
                t_send_ns=metadata.t_send_ns,
                t_recv_ns=hub.last_recv_ns,
                t_decode_ns=hub.last_decode_ns,
            )
            global_seq = submitted
            result_keys[global_seq] = (camera_id, metadata.seq_id)
            wire_sizes[global_seq] = HEADER_SIZE + len(msg.encode("utf-8")) + metadata.payload_len
            worker.submit(image, seq_id=global_seq, timestamps=timestamps)
            received += 1
            submitted += 1
        for thread in threads:
            thread.join(5)
            if thread.is_alive():
                raise RuntimeError("Scenario D sender did not stop")
    worker.close()
    if errors:
        raise RuntimeError(f"Scenario D sender failed: {errors}")
    inference_results = 0
    reused = 0
    joined_keys: list[dict[str, object]] = []
    while True:
        try:
            result = worker.get_result(timeout=0)
        except queue.Empty:
            break
        telemetry.record(
            result.timestamps,
            wire_bytes=wire_sizes[result.seq_id],
        )
        camera_id, source_seq = result_keys[result.seq_id]
        joined_keys.append(
            {"camera_id": camera_id, "source_seq": source_seq, "worker_seq": result.seq_id}
        )
        inference_results += 1
        reused += int(result.reused)
    if inference_results == 0:
        raise RuntimeError("Scenario D produced no real ONNX results")
    snapshot = telemetry.snapshot()

    comparison_frames = load_video_frames(30, start_frame=300)
    inference_variants = {
        "threads_1": _inference_microbenchmark(comparison_frames, threads=1, skip=1),
        "threads_4": _inference_microbenchmark(comparison_frames, threads=4, skip=1),
        "threads_1_skip_3": _inference_microbenchmark(comparison_frames, threads=1, skip=3),
    }
    thread_speedup = (
        inference_variants["threads_4"]["fps"] / inference_variants["threads_1"]["fps"]
    )
    skip_speedup = (
        inference_variants["threads_1_skip_3"]["fps"]
        / inference_variants["threads_1"]["fps"]
    )
    return ScenarioResult(
        "D",
        "passed",
        {
            "sender_count": 3,
            "frames_per_sender": config.frames_d,
            "received": received,
            "submitted": submitted,
            "inference_results": inference_results,
            "joined_key_sample": joined_keys[:12],
            "reused": reused,
            "send_drops": sum(values["dropped"] for values in sender_stats.values()),
            "inference_queue_drops": worker.dropped,
            "telemetry": snapshot,
            "inference_variants": inference_variants,
            "thread_4_speedup": thread_speedup,
            "skip_3_speedup": skip_speedup,
            "thermal": {
                "simulated": True,
                "hardware": "Raspberry Pi 4B policy simulation on Windows",
                "raw_curve_c": [55, 82, 65],
                "samples": thermal_samples,
                "quality_min": min(sample["quality"] for sample in thermal_samples),
                "quality_max": max(sample["quality"] for sample in thermal_samples),
                "smoothed_max_c": max(sample["smoothed_c"] for sample in thermal_samples),
            },
        },
        ["Thermal readings are injected policy inputs, not physical Raspberry Pi telemetry."],
    )
