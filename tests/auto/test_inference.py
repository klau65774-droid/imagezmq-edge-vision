"""Real MobileNetV2 asynchronous worker tests."""

import time
from pathlib import Path

import numpy as np
import pytest

from imagezmq._clock import monotonic_ns
from imagezmq.inference import ONNXInferenceWorker
from imagezmq.sources import ImageDirFrameSource
from imagezmq.telemetry import FrameTimestamps


def _real_frame() -> np.ndarray:
    with ImageDirFrameSource("datasets/hagrid_sample") as source:
        image = source.read()
        assert image is not None
        return image


@pytest.mark.timeout(20)
def test_real_model_output_and_input_validation() -> None:
    image = _real_frame()
    worker = ONNXInferenceWorker(
        "datasets/mobilenetv2-12.onnx",
        intra_op_num_threads=1,
        warmup_frames=5,
    )
    worker.start(warmup_frame=image)
    try:
        accepted = worker.submit(
            image,
            seq_id=7,
            timestamps=FrameTimestamps(t_capture_ns=monotonic_ns()),
        )
        assert accepted.accepted
        result = worker.get_result(timeout=10)
        assert result.output.shape == (1000,)
        assert result.output.dtype == np.float32
        assert np.isfinite(result.output).all()
        assert 0 <= result.class_index < 1000
        assert result.seq_id == result.source_seq_id == 7
        assert not result.reused
        assert result.inference_ns > 0
        with pytest.raises(ValueError, match="3-D"):
            worker.submit(
                np.zeros((2, 2), dtype=np.uint8),
                seq_id=8,
                timestamps=FrameTimestamps(t_capture_ns=1),
            )
    finally:
        worker.close()


@pytest.mark.timeout(20)
def test_infer_every_three_marks_two_results_reused() -> None:
    image = _real_frame()
    worker = ONNXInferenceWorker(
        "datasets/mobilenetv2-12.onnx",
        infer_every_n=3,
        warmup_frames=1,
        capacity=8,
    )
    worker.start(warmup_frame=image)
    try:
        results = []
        for seq_id in (1, 2, 3):
            worker.submit(
                image,
                seq_id=seq_id,
                timestamps=FrameTimestamps(t_capture_ns=monotonic_ns()),
            )
            results.append(worker.get_result(timeout=10))
        assert [result.reused for result in results] == [False, True, True]
        assert results[1].source_seq_id == results[2].source_seq_id == 1
        assert results[1].inference_ns == results[2].inference_ns == 0
        assert np.array_equal(results[0].output, results[1].output)
    finally:
        worker.close()


@pytest.mark.timeout(20)
def test_frame_difference_reuse_is_opt_in() -> None:
    image = _real_frame()
    worker = ONNXInferenceWorker(
        "datasets/mobilenetv2-12.onnx",
        infer_every_n=1,
        frame_diff_threshold=0.01,
        warmup_frames=1,
    )
    worker.start(warmup_frame=image)
    try:
        for seq_id in (10, 11):
            worker.submit(
                image,
                seq_id=seq_id,
                timestamps=FrameTimestamps(t_capture_ns=monotonic_ns()),
            )
            result = worker.get_result(timeout=10)
        assert result.seq_id == 11
        assert result.source_seq_id == 10
        assert result.reused
    finally:
        worker.close()


def test_inference_close_and_cache_edge_cases(tmp_path: Path) -> None:
    missing = ONNXInferenceWorker(tmp_path / "missing.onnx", warmup_frames=0)
    with pytest.raises(RuntimeError, match="ONNX"):
        missing.start()
    missing.close()

    worker = ONNXInferenceWorker(
        "datasets/mobilenetv2-12.onnx",
        capacity=1,
        warmup_frames=0,
    )
    image = _real_frame()
    worker.start(warmup_frame=image)
    for seq_id in range(20):
        worker.submit(
            image,
            seq_id=seq_id,
            timestamps=FrameTimestamps(t_capture_ns=seq_id + 1),
        )
    started = time.monotonic()
    worker.close()
    assert time.monotonic() - started < 5
    assert not worker.is_running


def test_worker_failure_is_reported_to_the_caller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onnxruntime as ort

    class BoomSession:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        def get_inputs(self) -> list[object]:
            return [type("Input", (), {"name": "input"})()]

        def run(self, *args: object, **kwargs: object) -> list[object]:
            raise RuntimeError("boom")

    monkeypatch.setattr(ort, "InferenceSession", BoomSession)
    worker = ONNXInferenceWorker(tmp_path / "unused.onnx", warmup_frames=0)
    worker.start()
    try:
        worker.submit(
            np.zeros((4, 4, 3), dtype=np.uint8),
            seq_id=1,
            timestamps=FrameTimestamps(t_capture_ns=1),
        )
        with pytest.raises(RuntimeError, match="failed"):
            worker.get_result(timeout=2)
    finally:
        worker.close()
