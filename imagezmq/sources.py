"""Hardware-abstracted OpenCV, video-file, image-dir, and Pi camera sources."""

from __future__ import annotations

import contextlib
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

import numpy as np

from imagezmq._clock import monotonic_ns
from imagezmq._opencv import load_cv2
from imagezmq.protocol import ImageArray

if TYPE_CHECKING:
    import cv2

SourceT = TypeVar("SourceT", bound="FrameSource")


class FrameSource(ABC):
    """A context-managed source returning BGR-compatible NumPy frames."""

    @abstractmethod
    def open(self) -> FrameSource:
        raise NotImplementedError

    @abstractmethod
    def read(self) -> ImageArray | None:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self: SourceT) -> SourceT:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()


class VideoFileFrameSource(FrameSource):
    def __init__(
        self,
        path: str | Path,
        *,
        loop: bool = False,
        fps_limit: float | None = None,
        start_frame: int = 0,
    ) -> None:
        if start_frame < 0 or (fps_limit is not None and fps_limit <= 0):
            raise ValueError("invalid video start frame/FPS limit")
        self.path = Path(path)
        self.loop = loop
        self.fps_limit = fps_limit
        self.start_frame = start_frame
        self._capture: cv2.VideoCapture | None = None
        self._next_frame_ns = 0

    def open(self) -> VideoFileFrameSource:
        if self._capture is not None:
            return self
        cv2 = load_cv2()
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"cannot open video source {self.path}")
        if self.start_frame:
            capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self._capture = capture
        self._next_frame_ns = monotonic_ns()
        return self

    def read(self) -> ImageArray | None:
        if self._capture is None:
            self.open()
        capture = self._capture
        assert capture is not None
        if self.fps_limit is not None:
            now = monotonic_ns()
            if now < self._next_frame_ns:
                time.sleep((self._next_frame_ns - now) / 1_000_000_000)
            self._next_frame_ns = max(now, self._next_frame_ns) + int(1e9 / self.fps_limit)
        ok, frame = capture.read()
        if ok:
            return cast("ImageArray", frame)
        if self.loop:
            capture.set(load_cv2().CAP_PROP_POS_FRAMES, self.start_frame)
            ok, frame = capture.read()
            if ok:
                return cast("ImageArray", frame)
        return None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class ImageDirFrameSource(FrameSource):
    _suffixes = {".jpg", ".jpeg", ".png"}

    def __init__(self, path: str | Path, *, loop: bool = False) -> None:
        self.path = Path(path)
        self.loop = loop
        self._paths: list[Path] = []
        self._index = 0
        self._opened = False
        self.last_path: Path | None = None

    def open(self) -> ImageDirFrameSource:
        if self._opened:
            return self
        if not self.path.is_dir():
            raise RuntimeError(f"cannot open image directory {self.path}")
        self._paths = sorted(
            (
                candidate
                for candidate in self.path.rglob("*")
                if candidate.is_file() and candidate.suffix.lower() in self._suffixes
            ),
            key=lambda candidate: candidate.as_posix(),
        )
        self._index = 0
        self._opened = True
        return self

    def read(self) -> ImageArray | None:
        if not self._opened:
            self.open()
        if self._index >= len(self._paths):
            if not self.loop or not self._paths:
                return None
            self._index = 0
        path = self._paths[self._index]
        self._index += 1
        cv2 = load_cv2()
        try:
            buffer = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        except OSError as exc:
            raise RuntimeError(f"cannot decode image {path}") from exc
        except Exception as exc:
            if type(exc).__module__.split(".", 1)[0] != "cv2":
                raise
            raise RuntimeError(f"cannot decode image {path}") from exc
        if image is None:
            raise RuntimeError(f"cannot decode image {path}")
        self.last_path = path
        return cast("ImageArray", image)

    def close(self) -> None:
        self._opened = False
        self._index = 0
        self.last_path = None


class OpenCVCameraSource(FrameSource):
    def __init__(
        self,
        device: int = 0,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> OpenCVCameraSource:
        if self._capture is not None:
            return self
        cv2 = load_cv2()
        capture = cv2.VideoCapture(self.device)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"cannot open OpenCV camera device {self.device}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        self._capture = capture
        return self

    def read(self) -> ImageArray | None:
        if self._capture is None:
            self.open()
        capture = self._capture
        assert capture is not None
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"camera device {self.device} failed to return a frame")
        return cast("ImageArray", frame)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class PiCamera2Source(FrameSource):
    """Picamera2 adapter with no import-time Raspberry Pi dependency."""

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 480,
        pixel_format: str = "BGR888",
    ) -> None:
        self.width = width
        self.height = height
        self.pixel_format = pixel_format
        self._camera: object | None = None
        self._started = False

    def open(self) -> PiCamera2Source:
        if self._camera is not None:
            return self
        try:
            from picamera2 import Picamera2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Picamera2 is only available on supported Raspberry Pi OS") from exc
        camera = Picamera2()
        try:
            configuration = camera.create_video_configuration(
                main={"format": self.pixel_format, "size": (self.width, self.height)}
            )
            camera.configure(configuration)
            camera.start()
        except Exception:
            with contextlib.suppress(Exception):
                camera.close()
            raise
        self._camera = camera
        self._started = True
        return self

    def read(self) -> ImageArray:
        if self._camera is None:
            self.open()
        camera = self._camera
        assert camera is not None
        frame = np.asarray(camera.capture_array())  # type: ignore[attr-defined]
        cv2 = load_cv2()
        if self.pixel_format.upper() == "RGB888":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif self.pixel_format.upper() in {"BGRA8888", "RGBA8888"} and frame.ndim == 3:
            code = (
                cv2.COLOR_BGRA2BGR
                if self.pixel_format.upper() == "BGRA8888"
                else cv2.COLOR_RGBA2BGR
            )
            frame = cv2.cvtColor(frame, code)
        return cast("ImageArray", frame)

    def close(self) -> None:
        camera = self._camera
        if camera is None:
            return
        if self._started:
            camera.stop()  # type: ignore[attr-defined]
        camera.close()  # type: ignore[attr-defined]
        self._camera = None
        self._started = False
