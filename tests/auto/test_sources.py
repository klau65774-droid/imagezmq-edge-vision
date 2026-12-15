"""Real-data and hardware-boundary tests for frame sources."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from imagezmq.sources import (
    ImageDirFrameSource,
    OpenCVCameraSource,
    PiCamera2Source,
    VideoFileFrameSource,
)


def test_video_file_reads_real_frame_and_start_offset() -> None:
    with VideoFileFrameSource("datasets/vtest.avi") as source:
        image = source.read()
        assert image is not None
        assert image.shape == (576, 768, 3)
        assert int(image.sum()) > 0
    with VideoFileFrameSource("datasets/vtest.avi", start_frame=200) as source:
        assert source.read() is not None


def test_image_dir_reads_real_unicode_safe_images_deterministically() -> None:
    first = ImageDirFrameSource("datasets/hagrid_sample")
    second = ImageDirFrameSource("datasets/hagrid_sample")
    first.open()
    second.open()
    images = []
    for _ in range(50):
        image = first.read()
        other = second.read()
        assert image is not None and other is not None
        assert image.ndim == 3 and image.shape[2] == 3
        assert first.last_path == second.last_path
        images.append(image)
    assert len({path for path in [first.last_path]}) == 1
    assert first.read() is None
    first.close()
    second.close()


def test_image_dir_loop_and_opencv_samples() -> None:
    source = ImageDirFrameSource("datasets/images", loop=True)
    source.open()
    first = source.read()
    assert first is not None and first.size > 0
    for _ in range(7):
        assert source.read() is not None
    looped = source.read()
    assert looped is not None
    assert np.array_equal(looped, first)
    source.close()


def test_source_empty_and_exhaustion_behavior(tmp_path: Path) -> None:
    empty = ImageDirFrameSource(tmp_path)
    empty.open()
    assert empty.read() is None
    empty.close()

    video = VideoFileFrameSource("datasets/vtest.avi", start_frame=790)
    video.open()
    for _ in range(5):
        assert video.read() is not None
    assert video.read() is None
    video.close()


def test_unavailable_camera_and_video_are_explicit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class FailedCapture:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            return None

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FailedCapture())
    with pytest.raises(RuntimeError, match="cannot open"):
        OpenCVCameraSource(3).open()
    with pytest.raises(RuntimeError, match="cannot open"):
        VideoFileFrameSource(tmp_path / "missing.avi").open()


def test_picamera2_import_is_lazy_and_capture_is_bgr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[object] = []
    expected = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)

    class FakePicamera2:
        def __init__(self) -> None:
            created.append(self)
            self.configured = False
            self.started = False

        def create_video_configuration(self, *, main: dict) -> dict:
            return {"main": main}

        def configure(self, config: dict) -> None:
            assert config["main"]["format"] == "BGR888"
            self.configured = True

        def start(self) -> None:
            self.started = True

        def capture_array(self) -> np.ndarray:
            return expected.copy()

        def stop(self) -> None:
            self.started = False

        def close(self) -> None:
            return None

    module = SimpleNamespace(Picamera2=FakePicamera2)
    monkeypatch.setitem(sys.modules, "picamera2", module)
    source = PiCamera2Source(width=2, height=2)
    assert created == []
    source.open()
    assert len(created) == 1
    image = source.read()
    assert np.array_equal(image, expected)
    source.close()


def test_picamera2_start_failure_closes_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []

    class FakePicamera2:
        def create_video_configuration(self, *, main: dict) -> dict:
            return {"main": main}

        def configure(self, config: dict) -> None:
            return None

        def start(self) -> None:
            raise RuntimeError("sensor failed")

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setitem(sys.modules, "picamera2", SimpleNamespace(Picamera2=FakePicamera2))
    source = PiCamera2Source()
    with pytest.raises(RuntimeError, match="sensor failed"):
        source.open()
    assert closed == [True]
    assert source._camera is None
