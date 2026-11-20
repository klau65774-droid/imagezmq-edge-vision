"""Public package export compatibility tests."""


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
