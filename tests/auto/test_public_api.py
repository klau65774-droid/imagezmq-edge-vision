"""Public package export compatibility tests."""

import subprocess
import sys


def test_package_import_does_not_load_optional_backends() -> None:
    script = (
        "import sys\n"
        "import imagezmq\n"
        "from imagezmq import ImageHub, ImageSender\n"
        "assert 'cv2' not in sys.modules, sorted(sys.modules)\n"
        "assert 'onnxruntime' not in sys.modules, sorted(sys.modules)\n"
        "assert 'picamera2' not in sys.modules\n"
        "assert ImageSender.__name__ and ImageHub.__name__\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_legacy_and_opt_in_public_exports() -> None:
    from imagezmq import (
        AdaptiveBitrateController,
        Codec,
        ImageHub,
        ImageSender,
        LatestFrameRingBuffer,
        ONNXInferenceWorker,
        ProtocolError,
        ReliableImageHub,
        ReliableImageSender,
        ThermalMonitor,
    )

    assert ImageSender.__module__ == "imagezmq.imagezmq"
    assert ImageHub.__module__ == "imagezmq.imagezmq"
    assert ReliableImageSender.__module__ == "imagezmq.reliable"
    assert ReliableImageHub.__module__ == "imagezmq.reliable"
    assert Codec.RAW.value == 0
    for public_type in (
        AdaptiveBitrateController,
        LatestFrameRingBuffer,
        ONNXInferenceWorker,
        ProtocolError,
        ThermalMonitor,
    ):
        assert public_type.__name__
