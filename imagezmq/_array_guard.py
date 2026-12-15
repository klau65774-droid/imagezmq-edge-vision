"""Bounds for the legacy JSON metadata plus raw-buffer image framing."""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import zmq

# Large enough for uncompressed 4K/8K frames, small enough to reject multi-GB bombs.
MAX_LEGACY_BYTES = 256 * 1024 * 1024
_MAX_DIMENSION = 16_384
_NUMERIC_KINDS = frozenset("buif")


def limit_legacy_socket(socket: zmq.Socket[bytes]) -> None:
    """Cap a single inbound ZMQ frame on the legacy REQ/REP and PUB/SUB sockets."""
    socket.setsockopt(zmq.MAXMSGSIZE, MAX_LEGACY_BYTES)


def reconstruct_array(
    metadata: object,
    payload: object,
) -> tuple[object, npt.NDArray[np.generic]]:
    """Rebuild an image from peer-supplied dtype and shape, or reject it.

    The legacy wire format puts ``dtype`` and ``shape`` in JSON. Only native
    numeric dtypes are accepted, and the declared shape must match the buffer
    that was actually received.
    """
    if not isinstance(metadata, dict):
        raise ValueError("image metadata must be a JSON object")
    dtype_text = metadata.get("dtype")
    shape = metadata.get("shape")
    if not isinstance(dtype_text, str) or not dtype_text or len(dtype_text) > 64:
        raise ValueError(f"unsupported image dtype: {dtype_text!r}")
    if not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 3:
        raise ValueError("unsupported image shape")
    dimensions: list[int] = []
    for dimension in shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise ValueError("unsupported image shape")
        if not 1 <= dimension <= _MAX_DIMENSION:
            raise ValueError("unsupported image shape")
        dimensions.append(dimension)
    try:
        dtype = np.dtype(dtype_text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported image dtype: {dtype_text!r}") from exc
    if dtype.kind not in _NUMERIC_KINDS or dtype.subdtype is not None or dtype.itemsize <= 0:
        raise ValueError(f"unsupported image dtype: {dtype_text!r}")
    try:
        # Keep the original buffer (including a zero-copy ZMQ frame) instead of
        # forcing a bytes copy. memoryview accepts both bytes and zmq.Frame.
        payload_view = memoryview(cast("bytes", payload)).cast("B")
    except (TypeError, ValueError, BufferError) as exc:
        raise ValueError("image payload must be a contiguous byte buffer") from exc
    expected = dtype.itemsize
    for dimension in dimensions:
        expected *= dimension
    if expected != payload_view.nbytes or expected > MAX_LEGACY_BYTES:
        raise ValueError(
            f"image payload size mismatch: expected {expected}, got {payload_view.nbytes}"
        )
    array = np.frombuffer(payload_view, dtype=dtype).reshape(tuple(dimensions))
    return metadata["msg"], array
