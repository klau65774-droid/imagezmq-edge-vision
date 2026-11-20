"""IZQ2 framing, integrity, and adversarial-input tests."""

import cv2
import numpy as np
import pytest

from imagezmq.protocol import (
    HEADER_SIZE,
    Codec,
    ProtocolError,
    decode_encoded_image,
    decode_frame,
    encode_frame,
    encode_jpg,
    update_send_timestamp,
)
from tests.auto.fuzz_vectors import build_fuzz_vectors


def _image(dtype: np.dtype | type = np.uint8) -> np.ndarray:
    return np.arange(36, dtype=dtype).reshape(3, 4, 3)


def test_header_has_exact_fixed_size() -> None:
    encoded = encode_frame(_image(), seq_id=1)
    assert HEADER_SIZE == 66
    assert len(encoded.header) == HEADER_SIZE
    assert encoded.metadata.seq_id == 1
    assert encoded.metadata.t_send_ns == 0


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_raw_roundtrip_whitelisted_dtypes(dtype: type) -> None:
    image = _image(dtype)
    encoded = encode_frame(image, seq_id=42, t_capture_ns=100)
    metadata, decoded = decode_frame(encoded.header, encoded.payload)
    assert isinstance(decoded, np.ndarray)
    assert metadata.shape == image.shape
    assert metadata.dtype == image.dtype
    assert np.array_equal(decoded, image)


@pytest.mark.parametrize("shape", [(6,), (2, 3), (2, 3, 1)])
def test_raw_roundtrip_supported_dimensions(shape: tuple[int, ...]) -> None:
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    encoded = encode_frame(image, seq_id=3)
    metadata, decoded = decode_frame(encoded.header, encoded.payload)
    assert metadata.shape == shape
    assert np.array_equal(decoded, image)


def test_noncontiguous_input_is_copied_not_reinterpreted() -> None:
    image = _image()[:, ::-1]
    encoded = encode_frame(image, seq_id=4)
    _, decoded = decode_frame(encoded.header, encoded.payload)
    assert np.array_equal(decoded, image)


def test_protocol_shape_edge_cases() -> None:
    with pytest.raises(ProtocolError, match="empty"):
        encode_frame(np.array([], dtype=np.uint8), seq_id=1)
    with pytest.raises(ProtocolError, match="native"):
        encode_frame(_image(np.dtype(">u2")), seq_id=1)
    with pytest.raises(ProtocolError, match="ndim"):
        encode_frame(np.zeros((1, 1, 1, 1), dtype=np.uint8), seq_id=1)
    with pytest.raises(ProtocolError, match="dtype"):
        encode_frame(np.array([{"not": "numeric"}], dtype=object), seq_id=1)


@pytest.mark.parametrize(("codec", "extension"), [(Codec.JPEG, ".jpg"), (Codec.PNG, ".png")])
def test_encoded_roundtrip(codec: Codec, extension: str) -> None:
    image = _image()
    encoded = encode_frame(image, codec, seq_id=5, jpeg_quality=92)
    metadata, payload = decode_frame(encoded.header, encoded.payload)
    assert isinstance(payload, bytes)
    decoded = decode_encoded_image(metadata, payload)
    assert decoded.shape == image.shape
    if codec == Codec.PNG:
        assert np.array_equal(decoded, image)
    else:
        assert np.mean(np.abs(decoded.astype(float) - image.astype(float))) < 10


def test_preencoded_jpg_supports_unknown_shape() -> None:
    ok, buffer = cv2.imencode(".jpg", _image())
    assert ok
    encoded = encode_jpg(buffer.tobytes(), seq_id=9)
    metadata, payload = decode_frame(encoded.header, encoded.payload)
    assert metadata.shape == ()
    assert decode_encoded_image(metadata, payload).shape == _image().shape


def test_send_timestamp_update_preserves_payload_and_crc() -> None:
    encoded = encode_frame(_image(), seq_id=10)
    header = update_send_timestamp(encoded.header, 999_999)
    metadata, decoded = decode_frame(header, encoded.payload)
    assert metadata.t_send_ns == 999_999
    assert metadata.crc32 == encoded.metadata.crc32
    assert np.array_equal(decoded, _image())


def test_crc_verification_is_configurable() -> None:
    encoded = encode_frame(_image(), seq_id=11)
    corrupted = bytearray(encoded.payload)
    corrupted[0] ^= 0xFF
    with pytest.raises(ProtocolError, match="CRC"):
        decode_frame(encoded.header, corrupted)
    _, decoded = decode_frame(encoded.header, corrupted, verify_crc=False)
    assert decoded.flat[0] == (_image().flat[0] ^ 0xFF)


def test_frame_budget_is_enforced_at_encode_and_decode() -> None:
    encoded = encode_frame(_image(), seq_id=12)
    with pytest.raises(ProtocolError, match="budget"):
        encode_frame(_image(), seq_id=12, max_frame_bytes=8)
    with pytest.raises(ProtocolError, match="budget"):
        decode_frame(encoded.header, encoded.payload, max_frame_bytes=8)


_VECTORS = build_fuzz_vectors()


@pytest.mark.parametrize(
    ("case_name", "header", "payload"),
    _VECTORS,
    ids=[case[0] for case in _VECTORS],
)
def test_adversarial_vector_rejected(case_name: str, header: bytes, payload: bytes) -> None:
    with pytest.raises(ProtocolError):
        decode_frame(header, payload)


def test_exactly_25_unique_adversarial_vectors() -> None:
    assert len(_VECTORS) == 25
    assert len({case[0] for case in _VECTORS}) == 25
