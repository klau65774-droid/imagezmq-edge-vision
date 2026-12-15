"""Compact IZQ2 image framing with strict, typed deserialization guards."""

import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from typing import TypeAlias, cast

import numpy as np
import numpy.typing as npt

from imagezmq._clock import monotonic_ns
from imagezmq._opencv import load_cv2

ImageArray: TypeAlias = npt.NDArray[np.generic]

MAGIC = b"IZQ2"
VERSION = 2
FLAG_CRC32 = 0x01
HEADER_SIZE = 66
MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_DIMENSION = 16_384

_HEADER = struct.Struct("<4sBBBBBBIIIQQQQQI")
_SEND_OFFSET = 46

_DTYPE_BY_CODE = {
    1: np.dtype(np.uint8),
    2: np.dtype(np.uint16),
    3: np.dtype(np.float32),
}
_CODE_BY_DTYPE = {dtype: code for code, dtype in _DTYPE_BY_CODE.items()}


class ProtocolError(ValueError):
    """A frame violates the IZQ2 wire contract."""


class Codec(IntEnum):
    """Supported payload codecs."""

    RAW = 0
    JPEG = 1
    PNG = 2


@dataclass(frozen=True)
class FrameMetadata:
    """Validated frame metadata decoded from an IZQ2 header."""

    flags: int
    codec: Codec
    dtype_code: int
    shape: tuple[int, ...]
    seq_id: int
    t_capture_ns: int
    t_encode_ns: int
    t_send_ns: int
    payload_len: int
    crc32: int

    @property
    def dtype(self) -> np.dtype[np.generic]:
        return cast("np.dtype[np.generic]", _DTYPE_BY_CODE[self.dtype_code])

    @property
    def ndim(self) -> int:
        return len(self.shape)


@dataclass(frozen=True)
class EncodedFrame:
    """An encoded header/payload pair and its source metadata."""

    header: bytes
    payload: bytes
    metadata: FrameMetadata


def _require_u64(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"{name} must fit an unsigned 64-bit integer")
    if not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise ProtocolError(f"{name} must fit an unsigned 64-bit integer")


def _codec(value: Codec | str) -> Codec:
    if isinstance(value, Codec):
        return value
    try:
        return Codec[value.upper()] if isinstance(value, str) else Codec(value)
    except (KeyError, ValueError) as exc:
        raise ProtocolError(f"unsupported codec: {value!r}") from exc


def _shape_and_dimensions(image: ImageArray) -> tuple[tuple[int, ...], int, int, int]:
    shape = tuple(int(dimension) for dimension in image.shape)
    if image.size == 0 or any(dimension <= 0 for dimension in shape):
        raise ProtocolError("empty arrays and zero dimensions are not supported")
    if image.ndim > 3:
        raise ProtocolError(f"ndim must be <= 3, got {image.ndim}")
    height = shape[0]
    width = shape[1] if image.ndim >= 2 else 1
    channels = shape[2] if image.ndim == 3 else 1
    if max(height, width, channels) > MAX_DIMENSION:
        raise ProtocolError(f"image dimensions must be <= {MAX_DIMENSION}")
    return shape, height, width, channels


def _pack(
    *,
    codec: Codec,
    dtype: np.dtype[np.generic],
    shape: tuple[int, ...],
    height: int,
    width: int,
    channels: int,
    seq_id: int,
    t_capture_ns: int,
    t_encode_ns: int,
    payload: bytes,
    max_frame_bytes: int,
) -> EncodedFrame:
    if max_frame_bytes <= 0 or len(payload) > max_frame_bytes:
        raise ProtocolError(f"payload exceeds {max_frame_bytes}-byte budget")
    _require_u64("seq_id", seq_id)
    _require_u64("t_capture_ns", t_capture_ns)
    _require_u64("t_encode_ns", t_encode_ns)
    try:
        dtype_code = _CODE_BY_DTYPE[dtype]
    except KeyError as exc:
        raise ProtocolError(f"unsupported dtype: {dtype}") from exc
    crc32 = zlib.crc32(payload) & 0xFFFFFFFF
    try:
        header = _HEADER.pack(
            MAGIC,
            VERSION,
            FLAG_CRC32,
            int(codec),
            dtype_code,
            len(shape),
            0,
            height,
            width,
            channels,
            seq_id,
            t_capture_ns,
            t_encode_ns,
            0,
            len(payload),
            crc32,
        )
    except struct.error as exc:
        raise ProtocolError("IZQ2 field does not fit the fixed header") from exc
    metadata = FrameMetadata(
        flags=FLAG_CRC32,
        codec=codec,
        dtype_code=dtype_code,
        shape=shape,
        seq_id=seq_id,
        t_capture_ns=t_capture_ns,
        t_encode_ns=t_encode_ns,
        t_send_ns=0,
        payload_len=len(payload),
        crc32=crc32,
    )
    return EncodedFrame(header, payload, metadata)


def encode_frame(
    image: ImageArray,
    codec: Codec | str = Codec.RAW,
    *,
    seq_id: int,
    t_capture_ns: int | None = None,
    jpeg_quality: int = 90,
    max_frame_bytes: int = MAX_FRAME_BYTES,
) -> EncodedFrame:
    """Encode a bounded NumPy image into the IZQ2 wire representation."""
    if not isinstance(image, np.ndarray):
        raise ProtocolError("image must be a NumPy array")
    if not image.dtype.isnative:
        raise ProtocolError(f"dtype must use native byte order: {image.dtype}")
    shape, height, width, channels = _shape_and_dimensions(image)
    selected = _codec(codec)
    dtype = image.dtype
    if dtype not in _CODE_BY_DTYPE:
        raise ProtocolError(f"unsupported dtype: {dtype}")
    capture_ns = monotonic_ns() if t_capture_ns is None else t_capture_ns
    contiguous = np.ascontiguousarray(image)
    if selected == Codec.RAW:
        payload = contiguous.tobytes(order="C")
    else:
        if dtype != np.dtype(np.uint8) or image.ndim != 3:
            raise ProtocolError("JPEG/PNG encoding requires a 3-D uint8 image")
        if selected == Codec.JPEG and channels != 3:
            raise ProtocolError("JPEG encoding requires exactly 3 channels")
        if selected == Codec.PNG and channels not in (3, 4):
            raise ProtocolError("PNG encoding requires 3 or 4 channels")
        if selected == Codec.JPEG and (
            isinstance(jpeg_quality, bool)
            or not isinstance(jpeg_quality, int)
            or not 0 <= jpeg_quality <= 100
        ):
            raise ProtocolError("jpeg_quality must be an integer in [0, 100]")
        cv2 = load_cv2()
        extension = ".jpg" if selected == Codec.JPEG else ".png"
        parameters = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if selected == Codec.JPEG else []
        try:
            ok, buffer = cv2.imencode(
                extension,
                cast("npt.NDArray[np.uint8]", contiguous),
                parameters,
            )
        except Exception as exc:
            if type(exc).__module__.split(".", 1)[0] != "cv2":
                raise
            raise ProtocolError(f"OpenCV {selected.name} encoding failed") from exc
        if not ok:
            raise ProtocolError(f"OpenCV {selected.name} encoding failed")
        payload = buffer.tobytes()
    return _pack(
        codec=selected,
        dtype=dtype,
        shape=shape,
        height=height,
        width=width,
        channels=channels,
        seq_id=seq_id,
        t_capture_ns=capture_ns,
        t_encode_ns=monotonic_ns(),
        payload=payload,
        max_frame_bytes=max_frame_bytes,
    )


def encode_jpg(
    jpg_buffer: bytes | bytearray | memoryview,
    *,
    seq_id: int,
    t_capture_ns: int | None = None,
    shape: tuple[int, int, int] | None = None,
    max_frame_bytes: int = MAX_FRAME_BYTES,
) -> EncodedFrame:
    """Wrap an existing JPEG buffer without recompressing it."""
    payload = bytes(jpg_buffer)
    capture_ns = monotonic_ns() if t_capture_ns is None else t_capture_ns
    dimensions = (0, 0, 0) if shape is None else shape
    if shape is not None and any(dimension <= 0 for dimension in dimensions):
        raise ProtocolError("encoded shape must contain three positive dimensions")
    actual_shape = () if shape is None else tuple(int(value) for value in shape)
    return _pack(
        codec=Codec.JPEG,
        dtype=np.dtype(np.uint8),
        shape=actual_shape,
        height=dimensions[0],
        width=dimensions[1],
        channels=dimensions[2],
        seq_id=seq_id,
        t_capture_ns=capture_ns,
        t_encode_ns=monotonic_ns(),
        payload=payload,
        max_frame_bytes=max_frame_bytes,
    )


def _decode_header(
    header: bytes | bytearray | memoryview,
    max_frame_bytes: int,
) -> tuple[FrameMetadata, int, int, int]:
    header_bytes = bytes(header)
    if len(header_bytes) != HEADER_SIZE:
        raise ProtocolError(f"truncated or oversized header: {len(header_bytes)} bytes")
    try:
        fields = _HEADER.unpack(header_bytes)
    except struct.error as exc:
        raise ProtocolError("invalid IZQ2 header") from exc
    (
        magic,
        version,
        flags,
        codec_value,
        dtype_code,
        ndim,
        reserved,
        height,
        width,
        channels,
        seq_id,
        capture_ns,
        encode_ns,
        send_ns,
        payload_len,
        crc32,
    ) = fields
    if magic != MAGIC or version != VERSION:
        raise ProtocolError("bad IZQ2 magic or unsupported version")
    if flags != FLAG_CRC32 or reserved != 0:
        raise ProtocolError("unsupported flags or nonzero reserved bits")
    try:
        codec = Codec(codec_value)
    except ValueError as exc:
        raise ProtocolError(f"invalid codec: {codec_value}") from exc
    if dtype_code not in _DTYPE_BY_CODE:
        raise ProtocolError(f"invalid or object-like dtype code: {dtype_code}")
    if ndim > 3:
        raise ProtocolError(f"invalid ndim: {ndim}")
    if payload_len > max_frame_bytes or max_frame_bytes <= 0:
        raise ProtocolError(f"payload exceeds {max_frame_bytes}-byte budget")
    if max(height, width, channels) > MAX_DIMENSION:
        raise ProtocolError("negative, overflowing, or excessive shape dimension")

    if codec == Codec.RAW:
        if ndim == 0:
            raise ProtocolError("RAW frames require 1 <= ndim <= 3")
        shape: tuple[int, ...]
        if ndim == 1:
            shape = (height,)
        elif ndim == 2:
            shape = (height, width)
        else:
            shape = (height, width, channels)
        if any(dimension <= 0 for dimension in shape):
            raise ProtocolError("RAW shape dimensions must be positive")
        if ndim == 1 and (width != 1 or channels != 1):
            raise ProtocolError("1-D RAW frames require canonical width/channel one")
        if ndim == 2 and channels != 1:
            raise ProtocolError("2-D RAW frames require canonical channel one")
    else:
        if dtype_code != 1:
            raise ProtocolError("encoded frames require uint8 dtype")
        if ndim == 0:
            if height or width or channels:
                raise ProtocolError("unknown encoded shape requires zero dimensions")
            shape = ()
        elif ndim == 3:
            if min(height, width, channels) <= 0:
                raise ProtocolError("encoded shape dimensions must be positive")
            shape = (height, width, channels)
        else:
            raise ProtocolError("encoded frames require unknown or 3-D shape")

    metadata = FrameMetadata(
        flags=flags,
        codec=codec,
        dtype_code=dtype_code,
        shape=shape,
        seq_id=seq_id,
        t_capture_ns=capture_ns,
        t_encode_ns=encode_ns,
        t_send_ns=send_ns,
        payload_len=payload_len,
        crc32=crc32,
    )
    return metadata, height, width, channels


def decode_frame(
    header: bytes | bytearray | memoryview,
    payload: bytes | bytearray | memoryview,
    *,
    max_frame_bytes: int = MAX_FRAME_BYTES,
    verify_crc: bool = True,
) -> tuple[FrameMetadata, ImageArray | bytes]:
    """Validate and decode one frame without allocating from untrusted shapes."""
    metadata, height, width, channels = _decode_header(header, max_frame_bytes)
    payload_bytes = bytes(payload)
    if len(payload_bytes) != metadata.payload_len:
        raise ProtocolError("payload length does not match IZQ2 header")
    if verify_crc and (zlib.crc32(payload_bytes) & 0xFFFFFFFF) != metadata.crc32:
        raise ProtocolError("CRC32 mismatch")
    if metadata.codec != Codec.RAW:
        decode_encoded_image(metadata, payload_bytes)
        return metadata, payload_bytes

    expected = height * width * channels * metadata.dtype.itemsize
    if expected != len(payload_bytes):
        raise ProtocolError(
            f"RAW byte count mismatch: expected {expected}, got {len(payload_bytes)}"
        )
    try:
        image = np.frombuffer(payload_bytes, dtype=metadata.dtype).reshape(metadata.shape)
    except (ValueError, TypeError) as exc:
        raise ProtocolError("RAW buffer reshape failed") from exc
    return metadata, image


_JPEG_SOF = {
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
}
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _jpeg_dimensions(payload: bytes) -> tuple[int, int, int] | None:
    """Return height, width, and component count from a JPEG SOF marker."""
    if len(payload) < 4 or payload[0:2] != b"\xff\xd8":
        return None
    index = 2
    while index + 3 < len(payload):
        if payload[index] != 0xFF:
            return None
        index += 1
        while index < len(payload) and payload[index] == 0xFF:
            index += 1
        if index >= len(payload):
            return None
        marker = payload[index]
        index += 1
        if marker in (0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if index + 1 >= len(payload):
            return None
        segment_length = int.from_bytes(payload[index : index + 2], "big")
        if segment_length < 2 or index + segment_length > len(payload):
            return None
        if marker == 0xDA:
            return None
        if marker in _JPEG_SOF:
            if segment_length < 8:
                return None
            height = int.from_bytes(payload[index + 3 : index + 5], "big")
            width = int.from_bytes(payload[index + 5 : index + 7], "big")
            components = payload[index + 7]
            return height, width, components
        index += segment_length
    return None


def _png_dimensions(payload: bytes) -> tuple[int, int, int] | None:
    """Return height, width, and channel count from a PNG IHDR chunk."""
    if len(payload) < 26 or not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    if payload[12:16] != b"IHDR":
        return None
    width = int.from_bytes(payload[16:20], "big")
    height = int.from_bytes(payload[20:24], "big")
    channels = _PNG_CHANNELS.get(payload[25])
    if channels is None:
        return None
    return height, width, channels


def _guard_encoded_container(metadata: FrameMetadata, payload: bytes) -> None:
    """Reject container dimensions before OpenCV allocates the decoded image."""
    sniffed: tuple[int, int, int] | None
    if metadata.codec == Codec.JPEG:
        sniffed = _jpeg_dimensions(payload)
    elif metadata.codec == Codec.PNG:
        sniffed = _png_dimensions(payload)
    else:
        sniffed = None
    if sniffed is None:
        return
    height, width, channels = sniffed
    if min(height, width, channels) <= 0 or max(height, width, channels) > MAX_DIMENSION:
        raise ProtocolError("negative, overflowing, or excessive shape dimension")
    if not metadata.shape:
        return
    if len(metadata.shape) != 3 or (height, width, channels) != metadata.shape:
        raise ProtocolError(
            "encoded container shape "
            f"{(height, width, channels)} differs from header {metadata.shape}"
        )


def decode_encoded_image(
    metadata: FrameMetadata,
    payload: bytes | bytearray | memoryview,
) -> ImageArray:
    """Decode validated JPEG/PNG bytes and verify any declared source shape."""
    if metadata.codec == Codec.RAW:
        raise ProtocolError("RAW frames do not require OpenCV decoding")
    payload_bytes = bytes(payload)
    _guard_encoded_container(metadata, payload_bytes)
    cv2 = load_cv2()
    buffer = np.frombuffer(payload_bytes, dtype=np.uint8)
    try:
        # UNCHANGED keeps a PNG alpha channel; COLOR would silently drop it and
        # then fail the declared-shape check after the pixels were already decoded.
        image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    except Exception as exc:
        if type(exc).__module__.split(".", 1)[0] != "cv2":
            raise
        raise ProtocolError(f"invalid {metadata.codec.name} payload") from exc
    if image is None:
        raise ProtocolError(f"invalid {metadata.codec.name} payload")
    if max(image.shape) > MAX_DIMENSION:
        raise ProtocolError("negative, overflowing, or excessive shape dimension")
    if metadata.shape and tuple(image.shape) != metadata.shape:
        raise ProtocolError(
            f"decoded shape {tuple(image.shape)} differs from header {metadata.shape}"
        )
    return cast("ImageArray", image)


def update_send_timestamp(header: bytes | bytearray | memoryview, t_send_ns: int) -> bytes:
    """Return a header with a new send timestamp; payload CRC remains unchanged."""
    header_bytes = bytes(header)
    if len(header_bytes) != HEADER_SIZE:
        raise ProtocolError("cannot timestamp a truncated IZQ2 header")
    mutable = bytearray(header_bytes)
    try:
        struct.pack_into("<Q", mutable, _SEND_OFFSET, t_send_ns)
    except struct.error as exc:
        raise ProtocolError("send timestamp must fit an unsigned 64-bit integer") from exc
    return bytes(mutable)
