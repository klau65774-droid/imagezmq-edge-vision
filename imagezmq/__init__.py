"""ImageZMQ upstream API plus opt-in edge-vision components."""

from .__version__ import (
    __author__,
    __author_email__,
    __copyright__,
    __description__,
    __license__,
    __title__,
    __url__,
    __version__,
)
from .adaptive import (
    AdaptationDecision,
    AdaptiveBitrateController,
    ThermalDecision,
    ThermalMonitor,
    ThermalPolicy,
    ThermalReading,
)
from .baseline import BaselineImageHub, BaselineImageSender
from .buffer import BufferClosed, LatestFrameRingBuffer, PutResult
from .chaos import ChaosConfig, ChaosProxy, ChaosStats, HubOutageController, ImpairmentModel
from .imagezmq import ImageHub, ImageSender, SerializingContext, SerializingSocket
from .inference import InferenceResult, ONNXInferenceWorker
from .protocol import (
    HEADER_SIZE,
    MAX_FRAME_BYTES,
    Codec,
    EncodedFrame,
    FrameMetadata,
    ProtocolError,
    decode_frame,
    encode_frame,
    encode_jpg,
)
from .reliable import ReliableImageHub, ReliableImageSender, SendResult
from .sources import (
    FrameSource,
    ImageDirFrameSource,
    OpenCVCameraSource,
    PiCamera2Source,
    VideoFileFrameSource,
)
from .telemetry import FrameTimestamps, Telemetry, psnr, ssim

__all__ = [
    "HEADER_SIZE",
    "MAX_FRAME_BYTES",
    "AdaptationDecision",
    "AdaptiveBitrateController",
    "BaselineImageHub",
    "BaselineImageSender",
    "BufferClosed",
    "ChaosConfig",
    "ChaosProxy",
    "ChaosStats",
    "Codec",
    "EncodedFrame",
    "FrameMetadata",
    "FrameSource",
    "FrameTimestamps",
    "HubOutageController",
    "ImageDirFrameSource",
    "ImageHub",
    "ImageSender",
    "ImpairmentModel",
    "InferenceResult",
    "LatestFrameRingBuffer",
    "ONNXInferenceWorker",
    "OpenCVCameraSource",
    "PiCamera2Source",
    "ProtocolError",
    "PutResult",
    "ReliableImageHub",
    "ReliableImageSender",
    "SendResult",
    "SerializingContext",
    "SerializingSocket",
    "Telemetry",
    "ThermalDecision",
    "ThermalMonitor",
    "ThermalPolicy",
    "ThermalReading",
    "VideoFileFrameSource",
    "__author__",
    "__author_email__",
    "__copyright__",
    "__description__",
    "__license__",
    "__title__",
    "__url__",
    "__version__",
    "decode_frame",
    "encode_frame",
    "encode_jpg",
    "psnr",
    "ssim",
]
