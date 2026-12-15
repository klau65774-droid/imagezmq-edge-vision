"""Opt-in DEALER/ROUTER image transport with bounded ACK/credit state."""

import base64
import binascii
import contextlib
import json
import math
import random
import uuid
from dataclasses import dataclass
from typing import cast

import numpy as np
import zmq

from imagezmq._clock import monotonic_ns
from imagezmq.adaptive import AdaptiveBitrateController
from imagezmq.protocol import (
    HEADER_SIZE,
    MAGIC,
    MAX_FRAME_BYTES,
    VERSION,
    Codec,
    EncodedFrame,
    FrameMetadata,
    ImageArray,
    ProtocolError,
    decode_encoded_image,
    decode_frame,
    encode_frame,
    encode_jpg,
    update_send_timestamp,
)

CONTROL_MAGIC = b"IZQ2CTL"
CONTROL_VERSION = 2
MAX_CONTROL_BYTES = 4096
MAX_MSG_BYTES = 1024
MAX_ENVELOPE_PARTS = 8


@dataclass(frozen=True)
class SendResult:
    seq_id: int
    queued: bool
    acknowledged: bool
    reply: bytes | None
    rtt_ns: int | None
    dropped: bool
    status: str


def _control_bytes(kind: str, **fields: object) -> bytes:
    document = {"v": CONTROL_VERSION, "type": kind, **fields}
    return json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _control_document(payload: bytes) -> dict[str, object]:
    if len(payload) > MAX_CONTROL_BYTES:
        raise ProtocolError("control message exceeds byte budget")
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("invalid control JSON") from exc
    if not isinstance(document, dict):
        raise ProtocolError("control JSON must be an object")
    if document.get("v") != CONTROL_VERSION or not isinstance(document.get("type"), str):
        raise ProtocolError("unsupported control version/type")
    return cast("dict[str, object]", document)


def _integer(document: dict[str, object], key: str, *, minimum: int = 0) -> int:
    value = document.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ProtocolError(f"control field {key} must be an integer >= {minimum}")
    return value


def _session(document: dict[str, object]) -> str:
    value = document.get("session")
    if not isinstance(value, str) or len(value) != 32:
        raise ProtocolError("invalid hub session")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ProtocolError("invalid hub session") from exc
    return value


def _configure_socket(
    socket: zmq.Socket[bytes],
    *,
    sndhwm: int,
    rcvhwm: int,
    sndtimeo: int,
    rcvtimeo: int,
    max_message_bytes: int,
) -> None:
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.SNDHWM, sndhwm)
    socket.setsockopt(zmq.RCVHWM, rcvhwm)
    socket.setsockopt(zmq.SNDTIMEO, sndtimeo)
    socket.setsockopt(zmq.RCVTIMEO, rcvtimeo)
    socket.setsockopt(zmq.IMMEDIATE, 0)
    socket.setsockopt(zmq.MAXMSGSIZE, max_message_bytes)


def _is_frame_header(part: bytes) -> bool:
    return len(part) == HEADER_SIZE and part.startswith(MAGIC) and part[4] == VERSION


def _message_kind(parts: list[bytes]) -> str:
    """Classify a routed multipart message as control, data, or invalid.

    A text label equal to the control magic must stay a data frame. A camera
    identity that merely starts with the IZQ2 prefix must stay a control frame.
    """
    has_control = len(parts) >= 2 and parts[-2] == CONTROL_MAGIC
    has_header = len(parts) >= 3 and _is_frame_header(parts[-3])
    if has_header and has_control:
        try:
            _control_document(parts[-1])
        except ProtocolError:
            return "data"
        return "control"
    if has_header:
        return "data"
    if has_control:
        return "control"
    return "invalid"


def _validate_message(msg: str) -> bytes:
    if not isinstance(msg, str):
        raise ProtocolError("msg must be a string")
    encoded = msg.encode("utf-8")
    if len(encoded) > MAX_MSG_BYTES:
        raise ProtocolError("msg exceeds 1024 UTF-8 bytes")
    return encoded


class ReliableImageSender:
    """A bounded DEALER sender with heartbeat, ACK, and reconnect support."""

    def __init__(
        self,
        connect_to: str = "tcp://127.0.0.1:5555",
        *,
        camera_id: str = "camera",
        codec: Codec | str = Codec.RAW,
        jpeg_quality: int = 90,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        sndhwm: int = 16,
        rcvhwm: int = 16,
        sndtimeo: int = 100,
        rcvtimeo: int = 100,
        poll_quantum_ms: int = 50,
        heartbeat_interval_ms: int = 500,
        liveness_timeout_ms: int = 1_500,
        reconnect_initial_ms: int = 100,
        reconnect_max_ms: int = 2_000,
        reconnect_jitter: float = 0.2,
        max_inflight: int = 4,
        ack_timeout_ms: int = 1_000,
        abr: AdaptiveBitrateController | None = None,
        seed: int = 0,
        curve_publickey: bytes | None = None,
        curve_secretkey: bytes | None = None,
        curve_serverkey: bytes | None = None,
    ) -> None:
        if not camera_id or len(camera_id.encode("utf-8")) > 255:
            raise ValueError("camera_id must be nonempty and at most 255 UTF-8 bytes")
        if max_inflight < 1 or ack_timeout_ms < 0 or poll_quantum_ms < 0:
            raise ValueError("invalid sender timeout/credit configuration")
        if heartbeat_interval_ms <= 0 or liveness_timeout_ms <= 0:
            raise ValueError("heartbeat/liveness timeouts must be positive")
        self.connect_to = connect_to
        self.camera_id = camera_id
        self.codec = Codec[codec.upper()] if isinstance(codec, str) else codec
        self.jpeg_quality = jpeg_quality
        self.max_frame_bytes = max_frame_bytes
        self.poll_quantum_ms = poll_quantum_ms
        self.heartbeat_interval_ns = heartbeat_interval_ms * 1_000_000
        self.liveness_timeout_ns = liveness_timeout_ms * 1_000_000
        self.reconnect_initial_ms = reconnect_initial_ms
        self.reconnect_max_ms = reconnect_max_ms
        self.reconnect_jitter = reconnect_jitter
        self.max_inflight = max_inflight
        self.ack_timeout_ms = ack_timeout_ms
        self.abr = abr
        self._curve_publickey = curve_publickey
        self._curve_secretkey = curve_secretkey
        self._curve_serverkey = curve_serverkey
        self._socket_options = {
            "sndhwm": sndhwm,
            "rcvhwm": rcvhwm,
            "sndtimeo": sndtimeo,
            "rcvtimeo": rcvtimeo,
            "max_message_bytes": max(max_frame_bytes, MAX_CONTROL_BYTES, HEADER_SIZE),
        }
        self._random = random.Random(seed)
        self._context = zmq.Context()
        self._socket: zmq.Socket[bytes] | None = None
        self._closed = False
        self._seq_id = 0
        self._credits = max_inflight
        self._pending: dict[int, int] = {}
        self._acks: dict[int, tuple[int, bytes]] = {}
        self._acked: set[int] = set()
        self._hub_session: str | None = None
        self._last_liveness_ns = monotonic_ns()
        self._last_heartbeat_ns = 0
        self._next_reconnect_ns = 0
        self._backoff_ms = reconnect_initial_ms
        self.reconnect_count = 0
        self.pong_count = 0
        self.last_rtt_ns: int | None = None
        try:
            self._open_socket()
        except BaseException:
            self._release_context()
            raise

    @property
    def credits(self) -> int:
        return self._credits

    @property
    def zmq_socket(self) -> zmq.Socket[bytes] | None:
        return self._socket

    def _release_context(self) -> None:
        self._closed = True
        socket = self._socket
        self._socket = None
        if socket is not None and not socket.closed:
            socket.close(0)
        if not self._context.closed:
            self._context.term()

    def _open_socket(self) -> None:
        if self._closed:
            return
        socket = self._context.socket(zmq.DEALER)
        try:
            socket.setsockopt(zmq.IDENTITY, self.camera_id.encode("utf-8"))
            _configure_socket(socket, **self._socket_options)
            if self._curve_secretkey is not None:
                if self._curve_publickey is None or self._curve_serverkey is None:
                    raise ValueError("Curve client requires public, secret, and server keys")
                socket.curve_publickey = self._curve_publickey
                socket.curve_secretkey = self._curve_secretkey
                socket.curve_serverkey = self._curve_serverkey
            socket.connect(self.connect_to)
        except BaseException:
            socket.close(0)
            raise
        self._socket = socket
        now = monotonic_ns()
        self._last_liveness_ns = now
        self._last_heartbeat_ns = 0
        self._send_control("HELLO", camera_id=self.camera_id)

    def _send_control(self, kind: str, **fields: object) -> bool:
        socket = self._socket
        if socket is None or self._closed:
            return False
        try:
            socket.send_multipart(
                [CONTROL_MAGIC, _control_bytes(kind, **fields)], zmq.NOBLOCK
            )
            return True
        except zmq.Again:
            return False

    def _schedule_reconnect(self) -> None:
        if self._socket is not None:
            self._socket.close(0)
            self._socket = None
        self._pending.clear()
        self._credits = self.max_inflight
        self._hub_session = None
        self.reconnect_count += 1
        jitter = self._random.uniform(-self.reconnect_jitter, self.reconnect_jitter)
        delay_ms = max(1, round(self._backoff_ms * (1 + jitter)))
        self._next_reconnect_ns = monotonic_ns() + delay_ms * 1_000_000
        self._backoff_ms = min(self.reconnect_max_ms, max(1, self._backoff_ms * 2))

    def _reset_inflight(self) -> None:
        self._pending.clear()
        self._acks.clear()
        self._acked.clear()
        self._credits = self.max_inflight

    def _handle_control(self, document: dict[str, object]) -> None:
        kind = document["type"]
        if kind == "PONG":
            session = _session(document)
            if self._hub_session is not None and session != self._hub_session:
                # The hub restarted on the same ZMQ connection. Heartbeats would
                # otherwise keep liveness fresh while old credits never return.
                self._reset_inflight()
            self._hub_session = session
            echo_ns = _integer(document, "echo_ns")
            now = monotonic_ns()
            if echo_ns and echo_ns <= now:
                self.last_rtt_ns = now - echo_ns
            self.pong_count += 1
        elif kind == "FRAME_ACK":
            session = _session(document)
            if self._hub_session is not None and session != self._hub_session:
                return
            seq_id = _integer(document, "seq")
            if seq_id in self._acked or seq_id not in self._pending:
                return
            reply_b64 = document.get("reply_b64", "")
            if not isinstance(reply_b64, str):
                raise ProtocolError("reply_b64 must be a string")
            try:
                reply = base64.b64decode(reply_b64, validate=True)
            except binascii.Error as exc:
                raise ProtocolError("invalid reply_b64") from exc
            self._acked.add(seq_id)
            sent_ns = self._pending.pop(seq_id, None)
            if sent_ns is not None:
                self._credits = min(self.max_inflight, self._credits + 1)
                rtt_ns = max(0, monotonic_ns() - sent_ns)
                self.last_rtt_ns = rtt_ns
                self._acks[seq_id] = (rtt_ns, reply)
                while len(self._acks) > 1024:
                    oldest = next(iter(self._acks))
                    del self._acks[oldest]
                    self._acked.discard(oldest)
        elif kind == "CREDIT":
            session = _session(document)
            if self._hub_session is None or session != self._hub_session:
                return
            grant = _integer(document, "grant", minimum=1)
            if grant > self.max_inflight:
                raise ProtocolError("credit grant exceeds configured window")
            available = max(0, self.max_inflight - len(self._pending))
            self._credits = min(self._credits + grant, available)
        else:
            raise ProtocolError(f"unexpected sender control type: {kind}")
        self._last_liveness_ns = monotonic_ns()
        self._backoff_ms = self.reconnect_initial_ms

    def _receive_controls(self) -> int:
        socket = self._socket
        if socket is None:
            return 0
        count = 0
        while count < 32:
            try:
                parts = socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            if len(parts) != 2 or parts[0] != CONTROL_MAGIC:
                continue
            try:
                self._handle_control(_control_document(parts[1]))
            except ProtocolError:
                continue
            count += 1
        return count

    def _service(self) -> None:
        if self._closed:
            return
        now = monotonic_ns()
        if self._socket is None:
            if now < self._next_reconnect_ns:
                return
            self._open_socket()
        self._receive_controls()
        now = monotonic_ns()
        if now - self._last_liveness_ns > self.liveness_timeout_ns:
            self._schedule_reconnect()
            return
        if now - self._last_heartbeat_ns >= self.heartbeat_interval_ns:
            self._send_control(
                "HEARTBEAT", camera_id=self.camera_id, sent_ns=monotonic_ns()
            )
            self._last_heartbeat_ns = now

    def poll(self, timeout_ms: int = 0) -> int:
        """Process pending controls and heartbeats within a bounded poll."""
        if self._closed:
            return 0
        self._service()
        socket = self._socket
        if socket is None:
            return 0
        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)
        events = dict(poller.poll(max(0, timeout_ms)))
        if not events:
            self._service()
            return 0
        count = self._receive_controls()
        self._service()
        return count

    def _next_sequence(self) -> int:
        self._seq_id = (self._seq_id + 1) & 0xFFFFFFFFFFFFFFFF
        if self._seq_id == 0:
            self._seq_id = 1
        return self._seq_id

    def send_image(
        self,
        msg: str,
        image: ImageArray,
        *,
        wait_for_ack: bool = False,
        t_capture_ns: int | None = None,
    ) -> SendResult:
        if self._closed:
            raise RuntimeError("sender is closed")
        seq_id = self._next_sequence()
        capture_ns = monotonic_ns() if t_capture_ns is None else t_capture_ns
        if self.abr is not None:
            decision = self.abr.update(
                rtt_ms=self.last_rtt_ns / 1_000_000 if self.last_rtt_ns else None
            )
            resized, jpg = self.abr.encode_jpeg(
                cast("np.ndarray", image), decision
            )
            encoded = encode_jpg(
                jpg,
                seq_id=seq_id,
                t_capture_ns=capture_ns,
                shape=cast("tuple[int, int, int]", tuple(resized.shape)),
                max_frame_bytes=self.max_frame_bytes,
            )
        else:
            encoded = encode_frame(
                image,
                self.codec,
                seq_id=seq_id,
                t_capture_ns=capture_ns,
                jpeg_quality=self.jpeg_quality,
                max_frame_bytes=self.max_frame_bytes,
            )
        return self._transmit(msg, encoded, wait_for_ack=wait_for_ack)

    def send_jpg(
        self,
        msg: str,
        jpg_buffer: bytes | bytearray | memoryview,
        *,
        shape: tuple[int, int, int] | None = None,
        wait_for_ack: bool = False,
        t_capture_ns: int | None = None,
    ) -> SendResult:
        if self._closed:
            raise RuntimeError("sender is closed")
        seq_id = self._next_sequence()
        encoded = encode_jpg(
            jpg_buffer,
            seq_id=seq_id,
            t_capture_ns=t_capture_ns,
            shape=shape,
            max_frame_bytes=self.max_frame_bytes,
        )
        return self._transmit(msg, encoded, wait_for_ack=wait_for_ack)

    def _wait_for_credit(self) -> bool:
        deadline = monotonic_ns() + min(self.ack_timeout_ms, 100) * 1_000_000
        while self._credits <= 0:
            now = monotonic_ns()
            if now >= deadline:
                return False
            self.poll(min(self.poll_quantum_ms, max(0, (deadline - now) // 1_000_000)))
        return True

    def _transmit(
        self,
        msg: str,
        encoded: EncodedFrame,
        *,
        wait_for_ack: bool,
    ) -> SendResult:
        msg_bytes = _validate_message(msg)
        self.poll(0)
        if not self._wait_for_credit():
            return SendResult(
                encoded.metadata.seq_id, False, False, None, None, True, "credit_exhausted"
            )
        socket = self._socket
        if socket is None:
            return SendResult(
                encoded.metadata.seq_id, False, False, None, None, True, "reconnecting"
            )
        send_ns = monotonic_ns()
        header = update_send_timestamp(encoded.header, send_ns)
        try:
            socket.send_multipart([header, msg_bytes, encoded.payload], zmq.NOBLOCK)
        except zmq.Again:
            return SendResult(
                encoded.metadata.seq_id, False, False, None, None, True, "send_queue_full"
            )
        seq_id = encoded.metadata.seq_id
        self._pending[seq_id] = send_ns
        self._credits -= 1
        if not wait_for_ack:
            return SendResult(seq_id, True, False, None, None, False, "queued")
        deadline = monotonic_ns() + self.ack_timeout_ms * 1_000_000
        while True:
            ack = self._acks.get(seq_id)
            if ack is not None:
                return SendResult(seq_id, True, True, ack[1], ack[0], False, "acknowledged")
            now = monotonic_ns()
            if now >= deadline or self._closed:
                return SendResult(
                    seq_id, True, False, None, None, False, "ack_timeout"
                )
            timeout_ms = min(self.poll_quantum_ms, max(0, math.ceil((deadline - now) / 1e6)))
            self.poll(timeout_ms)

    def close(self) -> None:
        if self._closed:
            return
        self._pending.clear()
        self._release_context()

    def __enter__(self) -> "ReliableImageSender":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()


class ReliableImageHub:
    """A ROUTER hub with identity envelopes and typed protocol rejection."""

    def __init__(
        self,
        open_port: str = "tcp://*:5555",
        *,
        bind: bool = True,
        auto_reply: bool = False,
        strict_protocol: bool = False,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        verify_crc: bool = True,
        sndhwm: int = 16,
        rcvhwm: int = 16,
        sndtimeo: int = 100,
        rcvtimeo: int = 100,
        poll_quantum_ms: int = 50,
        curve_secretkey: bytes | None = None,
    ) -> None:
        self.open_port = open_port
        self.bind = bind
        self.auto_reply = auto_reply
        self.strict_protocol = strict_protocol
        self.max_frame_bytes = max_frame_bytes
        self.verify_crc = verify_crc
        self.poll_quantum_ms = poll_quantum_ms
        self._session_id = uuid.uuid4().hex
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.ROUTER)
        self._closed = False
        try:
            _configure_socket(
                self._socket,
                sndhwm=sndhwm,
                rcvhwm=rcvhwm,
                sndtimeo=sndtimeo,
                rcvtimeo=rcvtimeo,
                max_message_bytes=max(max_frame_bytes, MAX_CONTROL_BYTES, HEADER_SIZE),
            )
            if curve_secretkey is not None:
                self._socket.curve_server = True
                self._socket.curve_secretkey = curve_secretkey
            if bind:
                self._socket.bind(open_port)
            else:
                self._socket.connect(open_port)
        except BaseException:
            self._closed = True
            self._socket.close(0)
            self._context.term()
            raise
        self._last_envelope: list[bytes] | None = None
        self._last_seq: int | None = None
        self.last_metadata: FrameMetadata | None = None
        self.last_camera_id: str | None = None
        self.last_recv_ns = 0
        self.last_decode_ns = 0
        self.protocol_errors = 0
        self.last_protocol_error: ProtocolError | None = None
        self.auto_completed = 0

    @property
    def zmq_socket(self) -> zmq.Socket[bytes]:
        return self._socket

    def _protocol_failure(self, error: ProtocolError) -> None:
        self.protocol_errors += 1
        self.last_protocol_error = error
        if self.strict_protocol:
            raise error

    def _send_pong(self, envelope: list[bytes], echo_ns: int) -> None:
        body = _control_bytes("PONG", session=self._session_id, echo_ns=echo_ns)
        with contextlib.suppress(zmq.Again):
            self._socket.send_multipart(envelope + [CONTROL_MAGIC, body], zmq.NOBLOCK)

    def _handle_control(self, envelope: list[bytes], payload: bytes) -> None:
        document = _control_document(payload)
        kind = document["type"]
        if kind == "HELLO":
            camera_id = document.get("camera_id")
            if not isinstance(camera_id, str) or not camera_id:
                raise ProtocolError("HELLO requires camera_id")
            self._send_pong(envelope, 0)
        elif kind == "HEARTBEAT":
            self._send_pong(envelope, _integer(document, "sent_ns"))
        else:
            raise ProtocolError(f"unexpected hub control type: {kind}")

    def _parse_data(
        self,
        parts: list[bytes],
    ) -> tuple[str, FrameMetadata, ImageArray | bytes]:
        envelope = parts[:-3]
        header, msg_bytes, payload = parts[-3:]
        if not 1 <= len(envelope) <= MAX_ENVELOPE_PARTS:
            raise ProtocolError("invalid routing envelope size")
        if len(msg_bytes) > MAX_MSG_BYTES:
            raise ProtocolError("msg exceeds 1024 bytes")
        try:
            msg = msg_bytes.decode("utf-8")
            camera_id = envelope[-1].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError("msg/camera identity must be UTF-8") from exc
        metadata, value = decode_frame(
            header,
            payload,
            max_frame_bytes=self.max_frame_bytes,
            verify_crc=self.verify_crc,
        )
        self._last_envelope = envelope
        self._last_seq = metadata.seq_id
        self.last_metadata = metadata
        self.last_camera_id = camera_id
        return msg, metadata, value

    def _receive(
        self,
        timeout_ms: int,
        *,
        want_jpg: bool,
        copy: bool,
    ) -> tuple[str, ImageArray] | tuple[str, bytes] | None:
        if self._closed:
            raise RuntimeError("hub is closed")
        if (
            self._last_envelope is not None
            and not self.auto_reply
            and self.send_reply(b"OK")
        ):
            self.auto_completed += 1
        deadline = monotonic_ns() + max(0, timeout_ms) * 1_000_000
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while True:
            now = monotonic_ns()
            remaining_ms = max(0, math.ceil((deadline - now) / 1e6))
            if remaining_ms == 0 and timeout_ms != 0:
                return None
            events = dict(poller.poll(min(remaining_ms, self.poll_quantum_ms)))
            if not events:
                if timeout_ms == 0 or monotonic_ns() >= deadline:
                    return None
                continue
            try:
                parts = self._socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                continue
            receive_ns = monotonic_ns()
            try:
                kind = _message_kind(parts)
                if kind == "control":
                    envelope = parts[:-2]
                    if not 1 <= len(envelope) <= MAX_ENVELOPE_PARTS:
                        raise ProtocolError("invalid control routing envelope")
                    self._handle_control(envelope, parts[-1])
                    continue
                if kind != "data":
                    raise ProtocolError("multipart message has no IZQ2 data marker")
                msg, metadata, value = self._parse_data(parts)
                if want_jpg:
                    if metadata.codec != Codec.JPEG or not isinstance(value, bytes):
                        raise ProtocolError("received frame is not JPEG")
                    result: tuple[str, ImageArray] | tuple[str, bytes] = (msg, value)
                elif isinstance(value, bytes):
                    image = decode_encoded_image(metadata, value)
                    result = (msg, image.copy() if copy else image)
                else:
                    result = (msg, value.copy() if copy else value)
                self.last_recv_ns = receive_ns
                self.last_decode_ns = monotonic_ns()
                if self.auto_reply:
                    self.send_reply(b"OK")
                return result
            except ProtocolError as exc:
                self._protocol_failure(exc)

    def recv_image(
        self, timeout_ms: int = 1_000, copy: bool = False
    ) -> tuple[str, ImageArray] | None:
        result = self._receive(timeout_ms, want_jpg=False, copy=copy)
        return cast("tuple[str, ImageArray] | None", result)

    def recv_jpg(
        self, timeout_ms: int = 1_000, copy: bool = False
    ) -> tuple[str, bytes] | None:
        result = self._receive(timeout_ms, want_jpg=True, copy=copy)
        return cast("tuple[str, bytes] | None", result)

    def send_reply(self, reply_message: bytes = b"OK") -> bool:
        if self._closed:
            return False
        envelope = self._last_envelope
        seq_id = self._last_seq
        if envelope is None or seq_id is None:
            return False
        body = _control_bytes(
            "FRAME_ACK",
            session=self._session_id,
            seq=seq_id,
            reply_b64=base64.b64encode(bytes(reply_message)).decode("ascii"),
        )
        if len(body) > MAX_CONTROL_BYTES:
            # Leave the envelope in place so the caller can retry a smaller reply.
            # An oversized ACK is dropped by the sender and would stick a credit.
            return False
        try:
            self._socket.send_multipart(envelope + [CONTROL_MAGIC, body], zmq.NOBLOCK)
        except zmq.Again:
            return False
        self._last_envelope = None
        self._last_seq = None
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._socket.close(0)
        self._context.term()

    def __enter__(self) -> "ReliableImageHub":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
