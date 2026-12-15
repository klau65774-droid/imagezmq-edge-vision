"""Direct DEALER/ROUTER transport contract tests."""

import threading
import time

import cv2
import numpy as np
import pytest
import zmq

from imagezmq.protocol import Codec, ProtocolError, encode_frame
from imagezmq.reliable import CONTROL_MAGIC, ReliableImageHub, ReliableImageSender


def _image() -> np.ndarray:
    return np.arange(36, dtype=np.uint8).reshape(3, 4, 3)


def _roundtrip(
    endpoint: str,
    codec: Codec = Codec.RAW,
    *,
    curve: bool = False,
) -> tuple[object, object, object, object]:
    received: dict[str, object] = {}
    errors: list[BaseException] = []
    server_secret = client_public = client_secret = None
    client_public, client_secret = zmq.curve_keypair()
    server_public, server_secret = zmq.curve_keypair()

    def serve() -> None:
        try:
            with ReliableImageHub(
                endpoint,
                auto_reply=False,
                poll_quantum_ms=10,
                curve_secretkey=server_secret if curve else None,
            ) as hub:
                item = hub.recv_image(timeout_ms=2_000)
                assert item is not None
                msg, image = item
                received["msg"] = msg
                received["image"] = image
                received["camera_id"] = hub.last_camera_id
                hub.send_reply(b"CUSTOM_REPLY")
                time.sleep(0.03)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    with ReliableImageSender(
        endpoint,
        camera_id="camera-route",
        codec=codec,
        ack_timeout_ms=2_000,
        poll_quantum_ms=10,
        curve_publickey=client_public if curve else None,
        curve_secretkey=client_secret if curve else None,
        curve_serverkey=server_public if curve else None,
    ) as sender:
        result = sender.send_image("label-one", _image(), wait_for_ack=True)
    thread.join(3)
    assert not thread.is_alive()
    if errors:
        raise errors[0]
    return received["msg"], received["image"], received["camera_id"], result


@pytest.mark.timeout(6)
@pytest.mark.parametrize("codec", [Codec.RAW, Codec.JPEG, Codec.PNG])
def test_reliable_roundtrip_msg_identity_and_ack(
    ephemeral_endpoint: str,
    codec: Codec,
) -> None:
    msg, image, camera_id, result = _roundtrip(ephemeral_endpoint, codec)
    assert msg == "label-one"
    assert camera_id == "camera-route"
    assert image.shape == _image().shape
    if codec != Codec.JPEG:
        assert np.array_equal(image, _image())
    assert result.queued and result.acknowledged
    assert result.reply == b"CUSTOM_REPLY"
    assert result.rtt_ns is not None and result.rtt_ns >= 0


@pytest.mark.timeout(6)
def test_reliable_curvezmq_roundtrip(ephemeral_endpoint: str) -> None:
    if not zmq.has("curve"):
        pytest.skip("PyZMQ was built without CurveZMQ")
    _, image, _, result = _roundtrip(ephemeral_endpoint, curve=True)
    assert np.array_equal(image, _image())
    assert result.acknowledged


@pytest.mark.timeout(6)
def test_reliable_preencoded_jpg_roundtrip(ephemeral_endpoint: str) -> None:
    ok, encoded = cv2.imencode(".jpg", _image())
    assert ok

    def serve() -> None:
        with ReliableImageHub(ephemeral_endpoint, auto_reply=True) as hub:
            item = hub.recv_jpg(timeout_ms=2_000)
            assert item is not None
            assert bytes(item[1]) == encoded.tobytes()
            time.sleep(0.03)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    with ReliableImageSender(
        ephemeral_endpoint, ack_timeout_ms=2_000, poll_quantum_ms=10
    ) as sender:
        result = sender.send_jpg("jpg-label", encoded.tobytes(), wait_for_ack=True)
    thread.join(3)
    assert result.acknowledged


@pytest.mark.timeout(6)
def test_three_camera_identities(ephemeral_endpoint: str) -> None:
    with ReliableImageHub(ephemeral_endpoint, auto_reply=True) as hub:
        senders = [
            ReliableImageSender(ephemeral_endpoint, camera_id=f"camera-{index}")
            for index in range(3)
        ]
        try:
            for index, sender in enumerate(senders):
                sender.send_image(f"label-{index}", _image() + index)
            received: dict[str, str] = {}
            for _ in range(3):
                item = hub.recv_image(timeout_ms=2_000)
                assert item is not None
                received[str(hub.last_camera_id)] = item[0]
            assert received == {
                "camera-0": "label-0",
                "camera-1": "label-1",
                "camera-2": "label-2",
            }
        finally:
            for sender in senders:
                sender.close()


@pytest.mark.timeout(6)
def test_auto_reply_is_idempotent(ephemeral_endpoint: str) -> None:
    with (
        ReliableImageHub(ephemeral_endpoint, auto_reply=True) as hub,
        ReliableImageSender(ephemeral_endpoint) as sender,
    ):
        sender.send_image("label", _image())
        assert hub.recv_image(timeout_ms=2_000) is not None
        assert 0 < hub.last_recv_ns <= hub.last_decode_ns
        assert not hub.send_reply(b"duplicate")


@pytest.mark.timeout(6)
def test_manual_mode_auto_completes_previous_frame(ephemeral_endpoint: str) -> None:
    with (
        ReliableImageHub(ephemeral_endpoint, auto_reply=False) as hub,
        ReliableImageSender(ephemeral_endpoint) as sender,
    ):
        sender.send_image("first", _image())
        sender.send_image("second", _image())
        assert hub.recv_image(timeout_ms=2_000)[0] == "first"
        assert hub.recv_image(timeout_ms=2_000)[0] == "second"
        assert hub.auto_completed == 1
        assert hub.send_reply(b"LAST")
        sender.poll(100)


@pytest.mark.timeout(6)
def test_credit_starvation_is_bounded(ephemeral_endpoint: str) -> None:
    with ReliableImageSender(
        ephemeral_endpoint,
        max_inflight=2,
        ack_timeout_ms=40,
        heartbeat_interval_ms=10_000,
        liveness_timeout_ms=20_000,
        poll_quantum_ms=5,
    ) as sender:
        first = sender.send_image("one", _image())
        second = sender.send_image("two", _image())
        third = sender.send_image("three", _image())
    assert first.queued and second.queued
    assert third.dropped and not third.queued
    assert third.status == "credit_exhausted"


@pytest.mark.timeout(6)
def test_close_is_idempotent_during_pending_ack(ephemeral_endpoint: str) -> None:
    started = time.monotonic()
    with ReliableImageSender(
        ephemeral_endpoint,
        ack_timeout_ms=50,
        heartbeat_interval_ms=10_000,
        poll_quantum_ms=5,
    ) as sender:
        result = sender.send_image("pending", _image(), wait_for_ack=True)
        assert result.queued and not result.acknowledged
        sender.close()
    sender.close()
    assert time.monotonic() - started < 1.5


@pytest.mark.timeout(6)
def test_heartbeat_receives_pong(ephemeral_endpoint: str) -> None:
    with (
        ReliableImageHub(ephemeral_endpoint) as hub,
        ReliableImageSender(
            ephemeral_endpoint,
            heartbeat_interval_ms=30,
            liveness_timeout_ms=2_000,
            poll_quantum_ms=5,
        ) as sender,
    ):
        assert hub.recv_image(timeout_ms=100) is None
        sender.poll(100)
        assert sender.pong_count >= 1


@pytest.mark.timeout(6)
def test_malformed_frame_is_skipped_then_hub_survives(ephemeral_endpoint: str) -> None:
    encoded = encode_frame(_image(), seq_id=1)
    bad_header = b"BAD!" + encoded.header[4:]
    context = zmq.Context()
    raw = context.socket(zmq.DEALER)
    raw.setsockopt(zmq.LINGER, 0)
    raw.setsockopt(zmq.IDENTITY, b"fuzzer")
    try:
        with ReliableImageHub(ephemeral_endpoint, poll_quantum_ms=5) as hub:
            raw.connect(ephemeral_endpoint)
            raw.send_multipart([bad_header, b"bad", encoded.payload])
            assert hub.recv_image(timeout_ms=500) is None
            assert hub.protocol_errors == 1
            with ReliableImageSender(ephemeral_endpoint) as sender:
                sender.send_image("valid", _image())
                item = hub.recv_image(timeout_ms=2_000)
                assert item is not None and item[0] == "valid"
                hub.send_reply()
    finally:
        raw.close()
        context.term()


@pytest.mark.timeout(6)
def test_strict_protocol_reraises(ephemeral_endpoint: str) -> None:
    encoded = encode_frame(_image(), seq_id=1)
    context = zmq.Context()
    raw = context.socket(zmq.DEALER)
    raw.setsockopt(zmq.LINGER, 0)
    try:
        with ReliableImageHub(ephemeral_endpoint, strict_protocol=True) as hub:
            raw.connect(ephemeral_endpoint)
            raw.send_multipart([b"short", b"bad", encoded.payload])
            with pytest.raises(ProtocolError):
                hub.recv_image(timeout_ms=1_000)
    finally:
        raw.close()
        context.term()


@pytest.mark.timeout(6)
def test_data_msg_equal_to_control_marker_is_not_misclassified(
    ephemeral_endpoint: str,
) -> None:
    with (
        ReliableImageHub(ephemeral_endpoint, auto_reply=True) as hub,
        ReliableImageSender(ephemeral_endpoint) as sender,
    ):
        sender.send_image(CONTROL_MAGIC.decode("ascii"), _image())
        item = hub.recv_image(timeout_ms=2_000)
        assert item is not None
        assert item[0] == "IZQ2CTL"
        assert hub.protocol_errors == 0


@pytest.mark.timeout(6)
def test_camera_id_prefix_is_not_parsed_as_a_frame(ephemeral_endpoint: str) -> None:
    with (
        ReliableImageHub(ephemeral_endpoint, auto_reply=True, poll_quantum_ms=5) as hub,
        ReliableImageSender(
            ephemeral_endpoint,
            camera_id="IZQ2-cam",
            heartbeat_interval_ms=20,
            poll_quantum_ms=5,
        ) as sender,
    ):
        deadline = time.monotonic() + 1.5
        while sender.pong_count < 1 and time.monotonic() < deadline:
            hub.recv_image(timeout_ms=20)
            sender.poll(20)
        assert sender.pong_count >= 1
        assert hub.protocol_errors == 0
        sender.send_image("prefixed", _image())
        item = hub.recv_image(timeout_ms=2_000)
        assert item is not None and item[0] == "prefixed"
        assert hub.last_camera_id == "IZQ2-cam"


@pytest.mark.timeout(6)
def test_oversized_reply_does_not_consume_the_ack(ephemeral_endpoint: str) -> None:
    with (
        ReliableImageHub(ephemeral_endpoint, auto_reply=False, poll_quantum_ms=5) as hub,
        ReliableImageSender(
            ephemeral_endpoint, max_inflight=1, ack_timeout_ms=500, poll_quantum_ms=5
        ) as sender,
    ):
        queued = sender.send_image("needs-ack", _image())
        assert queued.queued
        assert sender.credits == 0
        item = hub.recv_image(timeout_ms=2_000)
        assert item is not None
        assert hub.send_reply(b"x" * 4_000) is False
        assert hub.send_reply(b"OK") is True
        sender.poll(300)
        assert sender.credits == 1


def test_session_change_restores_credits_and_unknown_acks_are_bounded(
    ephemeral_endpoint: str,
) -> None:
    with ReliableImageSender(ephemeral_endpoint, max_inflight=4) as sender:
        session = "a" * 32
        sender._hub_session = session
        sender._pending = {index: 1 for index in range(1, 5)}
        sender._credits = 0
        sender._handle_control(
            {"v": 2, "type": "CREDIT", "session": session, "grant": 4}
        )
        assert sender.credits == 0
        for seq_id in range(10_000):
            sender._handle_control(
                {
                    "v": 2,
                    "type": "FRAME_ACK",
                    "session": session,
                    "seq": 1000 + seq_id,
                    "reply_b64": "",
                }
            )
        assert sender._acked == set()
        sender._handle_control(
            {"v": 2, "type": "PONG", "session": "b" * 32, "echo_ns": 0}
        )
        assert sender._hub_session == "b" * 32
        assert sender._pending == {}
        assert sender.credits == 4


def test_bind_and_curve_failures_release_zmq_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[zmq.Context] = []
    real_context = zmq.Context

    class TrackingContext(real_context):  # type: ignore[misc, valid-type]
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr("imagezmq.reliable.zmq.Context", TrackingContext)
    with pytest.raises(zmq.ZMQError):
        ReliableImageHub("tcp://")
    with pytest.raises(ValueError, match="Curve"):
        ReliableImageSender("tcp://127.0.0.1:5555", curve_secretkey=b"x")
    assert created
    assert all(context.closed for context in created)
