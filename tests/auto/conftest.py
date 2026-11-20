"""Shared fixtures for automated ImageZMQ tests."""

import pytest
import zmq


@pytest.fixture
def ephemeral_endpoint() -> str:
    """Reserve an ephemeral localhost port through PyZMQ, then release it."""
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.setsockopt(zmq.LINGER, 0)
    try:
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        return f"tcp://127.0.0.1:{port}"
    finally:
        socket.close()
        context.term()
