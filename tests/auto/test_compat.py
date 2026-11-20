"""Characterization tests for upstream compatibility."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
import zmq

from imagezmq import ImageHub, ImageSender, baseline
from imagezmq.baseline import BaselineImageHub, BaselineImageSender


def _sample_image() -> np.ndarray:
    return np.arange(36, dtype=np.uint8).reshape(3, 4, 3)


def _reqrep_roundtrip(
    endpoint: str,
    image: np.ndarray,
    *,
    noncontiguous: bool = False,
) -> tuple[str, np.ndarray, bytes]:
    def send() -> bytes:
        with ImageSender(endpoint) as sender:
            sender.zmq_socket.setsockopt(zmq.LINGER, 0)
            sender.zmq_socket.setsockopt(zmq.RCVTIMEO, 2_000)
            value = image[:, ::-1] if noncontiguous else image
            return sender.send_image("camera-a", value)

    with ImageHub(endpoint) as hub:
        hub.zmq_socket.setsockopt(zmq.RCVTIMEO, 2_000)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(send)
            msg, received = hub.recv_image()
            hub.send_reply(b"CUSTOM_OK")
            reply = future.result(timeout=3)
    expected = image[:, ::-1] if noncontiguous else image
    assert np.array_equal(received, expected)
    return msg, received, reply


@pytest.mark.timeout(6)
def test_legacy_reqrep_raw_roundtrip(ephemeral_endpoint: str) -> None:
    msg, image, reply = _reqrep_roundtrip(ephemeral_endpoint, _sample_image())
    assert msg == "camera-a"
    assert image.shape == (3, 4, 3)
    assert reply == b"CUSTOM_OK"


@pytest.mark.timeout(6)
def test_legacy_reqrep_noncontiguous_roundtrip(ephemeral_endpoint: str) -> None:
    _, image, _ = _reqrep_roundtrip(
        ephemeral_endpoint, _sample_image(), noncontiguous=True
    )
    assert np.array_equal(image, _sample_image()[:, ::-1])


@pytest.mark.timeout(6)
def test_legacy_reqrep_jpg_roundtrip(ephemeral_endpoint: str) -> None:
    image = _sample_image()
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    def send() -> bytes:
        with ImageSender(ephemeral_endpoint) as sender:
            sender.zmq_socket.setsockopt(zmq.LINGER, 0)
            sender.zmq_socket.setsockopt(zmq.RCVTIMEO, 2_000)
            return sender.send_jpg("camera-jpg", encoded.tobytes())

    with ImageHub(ephemeral_endpoint) as hub:
        hub.zmq_socket.setsockopt(zmq.RCVTIMEO, 2_000)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(send)
            msg, received = hub.recv_jpg()
            hub.send_reply(b"JPG_OK")
            reply = future.result(timeout=3)
    assert msg == "camera-jpg"
    assert bytes(received) == encoded.tobytes()
    assert reply == b"JPG_OK"


@pytest.mark.timeout(6)
def test_legacy_pubsub_raw_roundtrip(ephemeral_endpoint: str) -> None:
    image = _sample_image()
    received_event = threading.Event()

    def publish() -> None:
        with ImageSender(ephemeral_endpoint, REQ_REP=False) as sender:
            sender.zmq_socket.setsockopt(zmq.LINGER, 0)
            for _ in range(100):
                sender.send_image("camera-pub", image)
                if received_event.wait(0.01):
                    return

    with ImageHub(ephemeral_endpoint, REQ_REP=False) as hub:
        hub.zmq_socket.setsockopt(zmq.RCVTIMEO, 50)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(publish)
            deadline = time.monotonic() + 3
            while True:
                try:
                    msg, received = hub.recv_image()
                    break
                except zmq.Again:
                    if time.monotonic() >= deadline:
                        raise
            received_event.set()
            future.result(timeout=2)
    assert msg == "camera-pub"
    assert np.array_equal(received, image)


@pytest.mark.timeout(6)
def test_legacy_context_managers_close(ephemeral_endpoint: str) -> None:
    with ImageHub(ephemeral_endpoint) as hub:
        hub_socket = hub.zmq_socket
    assert hub_socket.closed

    def open_sender() -> zmq.Socket:
        with ImageSender(ephemeral_endpoint) as sender:
            return sender.zmq_socket

    with ThreadPoolExecutor(max_workers=1) as pool:
        sender_socket = pool.submit(open_sender).result(timeout=2)
    assert sender_socket.closed


def test_baseline_aliases_remain_upstream() -> None:
    assert BaselineImageSender is baseline.ImageSender
    assert BaselineImageHub is baseline.ImageHub
