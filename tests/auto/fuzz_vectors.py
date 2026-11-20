"""Deterministic adversarial IZQ2 vectors shared by protocol tests."""

import struct
import zlib

import numpy as np

from imagezmq.protocol import MAX_FRAME_BYTES, Codec, encode_frame, encode_jpg


def _u8(header: bytes, offset: int, value: int) -> bytes:
    mutable = bytearray(header)
    mutable[offset] = value & 0xFF
    return bytes(mutable)


def _u32(header: bytes, offset: int, value: int) -> bytes:
    mutable = bytearray(header)
    struct.pack_into("<I", mutable, offset, value & 0xFFFFFFFF)
    return bytes(mutable)


def _u64(header: bytes, offset: int, value: int) -> bytes:
    mutable = bytearray(header)
    struct.pack_into("<Q", mutable, offset, value)
    return bytes(mutable)


def build_fuzz_vectors() -> list[tuple[str, bytes, bytes]]:
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    raw = encode_frame(image, seq_id=7, t_capture_ns=123)
    header = raw.header
    payload = raw.payload
    jpeg = encode_frame(image, Codec.JPEG, seq_id=8)
    png = encode_frame(image, Codec.PNG, seq_id=9)

    bad_jpeg = encode_jpg(b"not-a-jpeg", seq_id=10)
    invalid_png_header = _u64(png.header, 54, 8)
    invalid_png_header = _u32(
        invalid_png_header, 62, zlib.crc32(b"not-png!") & 0xFFFFFFFF
    )

    return [
        ("bad_magic", b"BAD!" + header[4:], payload),
        ("unsupported_version", _u8(header, 4, 99), payload),
        ("unsupported_flags", _u8(header, 5, 0x80), payload),
        ("reserved_nonzero", _u8(header, 9, 1), payload),
        ("invalid_codec", _u8(header, 6, 99), payload),
        ("object_dtype", _u8(header, 7, 99), payload),
        ("invalid_ndim", _u8(header, 8, 4), payload),
        ("truncated_header", header[:40], payload),
        ("empty_header", b"", payload),
        ("truncated_payload", header, payload[:-1]),
        ("extra_payload", header, payload + b"x"),
        ("payload_length_mismatch", _u64(header, 54, len(payload) + 1), payload),
        ("over_budget", _u64(header, 54, MAX_FRAME_BYTES + 1), payload),
        ("zero_height", _u32(header, 10, 0), payload),
        ("zero_width", _u32(header, 14, 0), payload),
        ("zero_channels", _u32(header, 18, 0), payload),
        ("negative_height", _u32(header, 10, 0xFFFFFFFF), payload),
        ("overflow_width", _u32(header, 14, 0xFFFFFFFF), payload),
        ("overflow_channels", _u32(header, 18, 0xFFFFFFFE), payload),
        ("raw_byte_count_mismatch", _u32(header, 14, 8), payload),
        ("dtype_width_mismatch", _u8(header, 7, 2), payload),
        ("bad_crc", _u32(header, 62, raw.metadata.crc32 ^ 1), payload),
        ("invalid_jpeg_bytes", bad_jpeg.header, bad_jpeg.payload),
        ("invalid_png_bytes", invalid_png_header, b"not-png!"),
        ("encoded_invalid_shape", _u32(jpeg.header, 10, 0), jpeg.payload),
    ]
