"""Concurrency and policy tests for LatestFrameRingBuffer."""

import queue
import threading
import time

import pytest

from imagezmq.buffer import BufferClosed, LatestFrameRingBuffer


def test_drop_oldest_returns_the_evicted_item() -> None:
    buffer = LatestFrameRingBuffer[int](1, policy="drop_oldest")
    first = buffer.put(1)
    second = buffer.put(2)
    assert first.accepted and first.dropped_item is None
    assert second.accepted and second.dropped_item == 1
    assert buffer.dropped == 1
    assert buffer.get() == 2


def test_drop_newest_rejects_the_new_item() -> None:
    buffer = LatestFrameRingBuffer[int](1, policy="drop_newest")
    buffer.put(1)
    result = buffer.put(2)
    assert not result.accepted
    assert result.dropped_item == 2
    assert buffer.dropped == 1
    assert buffer.get() == 1


def test_block_policy_waits_for_space() -> None:
    buffer = LatestFrameRingBuffer[int](1, policy="block")
    buffer.put(1)
    started = threading.Event()
    finished = threading.Event()

    def produce() -> None:
        started.set()
        buffer.put(2, timeout=2)
        finished.set()

    thread = threading.Thread(target=produce)
    thread.start()
    assert started.wait(1)
    time.sleep(0.03)
    assert not finished.is_set()
    assert buffer.get() == 1
    assert finished.wait(1)
    assert buffer.get() == 2
    thread.join(1)


def test_get_and_block_put_timeouts() -> None:
    buffer = LatestFrameRingBuffer[int](1, policy="block")
    with pytest.raises(queue.Empty):
        buffer.get(timeout=0.01)
    buffer.put(1)
    result = buffer.put(2, timeout=0.01)
    assert not result.accepted
    assert result.dropped_item is None


def test_close_wakes_waiters_and_drains_existing_items() -> None:
    buffer = LatestFrameRingBuffer[int](1, policy="block")
    buffer.put(5)
    producer_errors: list[Exception] = []

    def blocked_put() -> None:
        try:
            buffer.put(6, timeout=5)
        except BufferClosed as exc:
            producer_errors.append(exc)

    thread = threading.Thread(target=blocked_put)
    thread.start()
    time.sleep(0.03)
    buffer.close()
    thread.join(1)
    assert not thread.is_alive()
    assert len(producer_errors) == 1
    assert buffer.get() == 5
    with pytest.raises(BufferClosed):
        buffer.get()
    with pytest.raises(BufferClosed):
        buffer.put(7)


def test_close_wakes_empty_consumer() -> None:
    buffer = LatestFrameRingBuffer[int](2)
    errors: list[Exception] = []

    def consume() -> None:
        try:
            buffer.get(timeout=5)
        except BufferClosed as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    time.sleep(0.03)
    buffer.close()
    thread.join(1)
    assert not thread.is_alive()
    assert len(errors) == 1


def test_concurrent_producers_and_consumers_preserve_accounting() -> None:
    buffer = LatestFrameRingBuffer[int](8, policy="drop_oldest")
    producer_count = 4
    items_per_producer = 100
    consumed: list[int] = []
    consumed_lock = threading.Lock()
    max_size = 0

    def produce(offset: int) -> None:
        nonlocal max_size
        for index in range(items_per_producer):
            buffer.put(offset * items_per_producer + index)
            max_size = max(max_size, buffer.qsize())

    def consume() -> None:
        local: list[int] = []
        try:
            while True:
                local.append(buffer.get())
        except BufferClosed:
            with consumed_lock:
                consumed.extend(local)

    consumers = [threading.Thread(target=consume) for _ in range(4)]
    producers = [threading.Thread(target=produce, args=(index,)) for index in range(producer_count)]
    for thread in consumers + producers:
        thread.start()
    for thread in producers:
        thread.join(3)
        assert not thread.is_alive()
    buffer.close()
    for thread in consumers:
        thread.join(3)
        assert not thread.is_alive()

    total = producer_count * items_per_producer
    assert len(consumed) + buffer.dropped == total
    assert len(set(consumed)) == len(consumed)
    assert max_size <= 8


def test_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        LatestFrameRingBuffer[int](0)
    with pytest.raises(ValueError):
        LatestFrameRingBuffer[int](1, policy="unknown")
