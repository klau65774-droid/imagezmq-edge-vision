"""Asynchronous, bounded ONNX Runtime inference with explicit cache reuse."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import numpy.typing as npt

from imagezmq._clock import monotonic_ns
from imagezmq._opencv import load_cv2
from imagezmq.buffer import BufferClosed, LatestFrameRingBuffer, PutResult
from imagezmq.telemetry import FrameTimestamps

if TYPE_CHECKING:
    import onnxruntime as ort  # type: ignore[import-untyped]

_RESULT_QUEUE_LIMIT = 1024


@dataclass(frozen=True)
class _InferenceRequest:
    image: npt.NDArray[np.uint8]
    seq_id: int
    timestamps: FrameTimestamps


@dataclass(frozen=True)
class InferenceResult:
    output: npt.NDArray[np.float32]
    class_index: int
    seq_id: int
    source_seq_id: int
    timestamps: FrameTimestamps
    inference_ns: int
    reused: bool


class ONNXInferenceWorker:
    """One worker-owned session fed by a bounded latest-frame queue."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        intra_op_num_threads: int = 1,
        capacity: int = 4,
        policy: Literal["drop_oldest", "drop_newest", "block"] = "drop_oldest",
        infer_every_n: int = 1,
        frame_diff_threshold: float | None = None,
        warmup_frames: int = 5,
    ) -> None:
        if intra_op_num_threads < 1 or infer_every_n < 1 or warmup_frames < 0:
            raise ValueError("invalid ONNX thread/skip/warmup configuration")
        if frame_diff_threshold is not None and not 0 <= frame_diff_threshold <= 1:
            raise ValueError("frame_diff_threshold must be in [0, 1]")
        self.model_path = Path(model_path)
        self.intra_op_num_threads = intra_op_num_threads
        self.infer_every_n = infer_every_n
        self.frame_diff_threshold = frame_diff_threshold
        self.warmup_frames = warmup_frames
        self._buffer = LatestFrameRingBuffer[_InferenceRequest](capacity, policy)
        self._results: queue.Queue[InferenceResult] = queue.Queue(maxsize=_RESULT_QUEUE_LIMIT)
        self._result_lock = threading.Lock()
        self._dropped_results = 0
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._session: ort.InferenceSession | None = None
        self._input_name: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def dropped(self) -> int:
        return self._buffer.dropped

    @property
    def dropped_results(self) -> int:
        with self._result_lock:
            return self._dropped_results

    @staticmethod
    def _validate_image(image: npt.NDArray[np.generic]) -> None:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("ONNX input must be a 3-D BGR image with three channels")
        if image.dtype != np.uint8 or image.size == 0:
            raise ValueError("ONNX input must be nonempty uint8 pixels")

    @staticmethod
    def _preprocess(
        image: npt.NDArray[np.generic],
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        ONNXInferenceWorker._validate_image(image)
        cv2 = load_cv2()
        resized = cv2.resize(
            cast("npt.NDArray[np.uint8]", image),
            (224, 224),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        small = rgb.astype(np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (small - mean) / std
        batch = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None]).astype(
            np.float32
        )
        return batch, small

    def start(self, warmup_frame: npt.NDArray[np.generic] | None = None) -> None:
        if self.is_running:
            return
        if self.warmup_frames > 0 and warmup_frame is None:
            warmup_frame = np.zeros((224, 224, 3), dtype=np.uint8)
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._run,
            args=(warmup_frame,),
            name="imagezmq-onnx",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(30):
            self.close()
            raise RuntimeError("ONNX worker initialization timed out")
        if self._error is not None:
            self.close()
            raise RuntimeError("ONNX worker initialization failed") from self._error

    def _run(self, warmup_frame: npt.NDArray[np.generic] | None) -> None:
        try:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError(
                    "onnxruntime is required for ONNX inference; install imagezmq[inference]"
                ) from exc
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.intra_op_num_threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            if self.warmup_frames:
                assert warmup_frame is not None
                batch, _ = self._preprocess(warmup_frame)
                for _ in range(self.warmup_frames):
                    self._session.run(None, {self._input_name: batch})
            self._ready.set()

            last_output: npt.NDArray[np.float32] | None = None
            last_class_index: int | None = None
            last_source_seq: int | None = None
            last_small: npt.NDArray[np.float32] | None = None
            processed = 0
            while True:
                try:
                    request = self._buffer.get(timeout=0.05)
                except queue.Empty:
                    continue
                except BufferClosed:
                    break
                batch, small = self._preprocess(request.image)
                difference = (
                    None
                    if last_small is None
                    else float(np.mean(np.abs(small - last_small)))
                )
                scheduled_reuse = processed % self.infer_every_n != 0
                similar_reuse = (
                    self.frame_diff_threshold is not None
                    and difference is not None
                    and difference < self.frame_diff_threshold
                )
                reused = (
                    last_output is not None
                    and last_class_index is not None
                    and last_source_seq is not None
                    and (scheduled_reuse or similar_reuse)
                )
                if reused:
                    assert last_output is not None
                    assert last_class_index is not None
                    assert last_source_seq is not None
                    output = last_output.copy()
                    class_index = last_class_index
                    source_seq = last_source_seq
                    inference_ns = 0
                    finished_ns = monotonic_ns()
                else:
                    started_ns = monotonic_ns()
                    assert self._session is not None
                    assert self._input_name is not None
                    raw_output = self._session.run(None, {self._input_name: batch})[0]
                    finished_ns = monotonic_ns()
                    output = np.asarray(raw_output, dtype=np.float32).squeeze(axis=0).copy()
                    class_index = int(np.argmax(output))
                    source_seq = request.seq_id
                    inference_ns = finished_ns - started_ns
                    last_output = output.copy()
                    last_class_index = class_index
                    last_source_seq = source_seq
                processed += 1
                last_small = small
                self._publish_result(
                    InferenceResult(
                        output=cast("npt.NDArray[np.float32]", output),
                        class_index=class_index,
                        seq_id=request.seq_id,
                        source_seq_id=source_seq,
                        timestamps=replace(request.timestamps, t_infer_ns=finished_ns),
                        inference_ns=inference_ns,
                        reused=reused,
                    )
                )
        except BaseException as exc:
            self._error = exc
            self._ready.set()
        finally:
            self._session = None

    def _publish_result(self, result: InferenceResult) -> None:
        """Keep the result queue bounded without blocking the worker thread."""
        with self._result_lock:
            if self._results.full():
                try:
                    self._results.get_nowait()
                except queue.Empty:
                    pass
                else:
                    self._dropped_results += 1
            self._results.put_nowait(result)

    def submit(
        self,
        image: npt.NDArray[np.generic],
        *,
        seq_id: int,
        timestamps: FrameTimestamps,
    ) -> PutResult[_InferenceRequest]:
        if not self.is_running:
            if self._error is not None:
                raise RuntimeError("ONNX worker failed") from self._error
            raise RuntimeError("ONNX worker is not running")
        self._validate_image(image)
        contiguous = np.ascontiguousarray(image)
        request = _InferenceRequest(
            image=cast("npt.NDArray[np.uint8]", contiguous),
            seq_id=seq_id,
            timestamps=timestamps,
        )
        return self._buffer.put(request)

    def get_result(self, timeout: float | None = None) -> InferenceResult:
        """Return the next result, or raise if the worker has died with an empty queue."""
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be nonnegative")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining < 0:
                remaining = 0.0
            slice_timeout = 0.05 if remaining is None else min(0.05, remaining)
            try:
                return self._results.get(timeout=slice_timeout)
            except queue.Empty:
                if self._error is not None and not self.is_running and self._results.empty():
                    raise RuntimeError("ONNX worker failed") from self._error
                if remaining is not None and remaining <= slice_timeout:
                    raise

    def close(self) -> None:
        self._buffer.close()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(5)
            if thread.is_alive():
                raise RuntimeError("ONNX worker did not stop")
        self._thread = None if thread is None or not thread.is_alive() else thread

    def __enter__(self) -> ONNXInferenceWorker:
        if not self.is_running:
            self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
