"""Thread-safe bounded queues that prefer fresh frames over stale backlog."""

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

T = TypeVar("T")
Policy = Literal["drop_oldest", "drop_newest", "block"]


class BufferClosed(RuntimeError):
    """An operation cannot continue because the buffer has closed."""


@dataclass(frozen=True)
class PutResult(Generic[T]):
    """Result of one bounded insertion."""

    accepted: bool
    dropped_item: T | None = None


class LatestFrameRingBuffer(Generic[T]):
    """A condition-variable ring with explicit overflow and close behavior."""

    def __init__(self, capacity: int, policy: Policy = "drop_oldest") -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least one")
        if policy not in ("drop_oldest", "drop_newest", "block"):
            raise ValueError(f"unknown overflow policy: {policy}")
        self.capacity = capacity
        self.policy = policy
        self._items: deque[T] = deque()
        self._condition = threading.Condition(threading.Lock())
        self._dropped = 0
        self._closed = False

    @staticmethod
    def _deadline(timeout: float | None) -> int | None:
        if timeout is None:
            return None
        if timeout < 0:
            raise ValueError("timeout must be nonnegative")
        return time.monotonic_ns() + int(timeout * 1_000_000_000)

    @staticmethod
    def _remaining(deadline: int | None) -> float | None:
        if deadline is None:
            return None
        return max(0.0, (deadline - time.monotonic_ns()) / 1_000_000_000)

    def put(self, item: T, timeout: float | None = None) -> PutResult[T]:
        """Insert an item, applying the configured policy when full."""
        deadline = self._deadline(timeout)
        with self._condition:
            while True:
                if self._closed:
                    raise BufferClosed("buffer is closed")
                if len(self._items) < self.capacity:
                    self._items.append(item)
                    self._condition.notify_all()
                    return PutResult(accepted=True)
                if self.policy == "drop_oldest":
                    dropped = self._items.popleft()
                    self._items.append(item)
                    self._dropped += 1
                    self._condition.notify_all()
                    return PutResult(accepted=True, dropped_item=dropped)
                if self.policy == "drop_newest":
                    self._dropped += 1
                    self._condition.notify_all()
                    return PutResult(accepted=False, dropped_item=item)
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= 0:
                    return PutResult(accepted=False)
                self._condition.wait(remaining)

    def get(self, timeout: float | None = None) -> T:
        """Return the oldest buffered item, waiting up to timeout when empty."""
        deadline = self._deadline(timeout)
        with self._condition:
            while not self._items:
                if self._closed:
                    raise BufferClosed("buffer is closed and empty")
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= 0:
                    raise queue.Empty
                self._condition.wait(remaining)
            item = self._items.popleft()
            self._condition.notify_all()
            return item

    def close(self) -> None:
        """Close idempotently and wake every blocked producer/consumer."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def qsize(self) -> int:
        with self._condition:
            return len(self._items)

    def empty(self) -> bool:
        return self.qsize() == 0

    def full(self) -> bool:
        return self.qsize() >= self.capacity

    @property
    def dropped(self) -> int:
        with self._condition:
            return self._dropped

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed
