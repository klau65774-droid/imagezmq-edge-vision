"""Scenario E live 25-case malformed-wire audit."""

import struct
import zlib
from dataclasses import dataclass

import numpy as np
import zmq

from imagezmq.protocol import MAX_FRAME_BYTES, Codec, encode_frame, encode_jpg
from imagezmq.reliable import ReliableImageHub, ReliableImageSender
from scripts.benchmark_common import BenchmarkConfig, ScenarioResult, allocate_endpoint


@dataclass(frozen=True)
class FuzzVector:
    name: str
    header: bytes
    payload: bytes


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


def build_benchmark_fuzz_vectors() -> list[FuzzVector]:
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    raw = encode_frame(image, seq_id=7, t_capture_ns=123)
    header, payload = raw.header, raw.payload
    jpeg = encode_frame(image, Codec.JPEG, seq_id=8)
    png = encode_frame(image, Codec.PNG, seq_id=9)
    bad_jpeg = encode_jpg(b"not-a-jpeg", seq_id=10)
    invalid_png_header = _u64(png.header, 54, 8)
    invalid_png_header = _u32(
        invalid_png_header, 62, zlib.crc32(b"not-png!") & 0xFFFFFFFF
    )
    rows = [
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
    return [
        FuzzVector(name, header_value, payload_value)
        for name, header_value, payload_value in rows
    ]


def run_scenario_e(config: BenchmarkConfig) -> ScenarioResult:
    del config  # Scenario E is always the full 25-case audit.
    endpoint = allocate_endpoint()
    context = zmq.Context()
    raw = context.socket(zmq.DEALER)
    raw.setsockopt(zmq.LINGER, 0)
    raw.setsockopt(zmq.IDENTITY, b"scenario-e-fuzzer")
    rejected = 0
    hub_crashes = 0
    unexpected_accepts: list[str] = []
    liveness_valid = False
    try:
        with ReliableImageHub(endpoint, auto_reply=True, poll_quantum_ms=5) as hub:
            raw.connect(endpoint)
            for index, vector in enumerate(build_benchmark_fuzz_vectors()):
                try:
                    raw.send_multipart([vector.header, vector.name.encode("ascii"), vector.payload])
                    item = hub.recv_image(timeout_ms=2_000 if index == 0 else 100)
                    if item is not None:
                        unexpected_accepts.append(vector.name)
                except Exception:
                    hub_crashes += 1
                    break
            rejected = hub.protocol_errors
            image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
            with ReliableImageSender(endpoint, camera_id="liveness") as sender:
                sender.send_image("valid-after-fuzz", image)
                item = hub.recv_image(timeout_ms=2_000)
                liveness_valid = item is not None and item[0] == "valid-after-fuzz"
    finally:
        raw.close()
        context.term()
    passed = rejected == 25 and hub_crashes == 0 and not unexpected_accepts and liveness_valid
    return ScenarioResult(
        "E",
        "passed" if passed else "failed",
        {
            "cases": 25,
            "rejected": rejected,
            "hub_crashes": hub_crashes,
            "unexpected_accepts": unexpected_accepts,
            "liveness_valid": liveness_valid,
        },
    )
