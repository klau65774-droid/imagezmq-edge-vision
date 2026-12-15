"""Seeded in-process link impairment and hub-outage scheduling."""

import heapq
import math
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

import zmq

from imagezmq._array_guard import MAX_LEGACY_BYTES
from imagezmq._clock import monotonic_ns


@dataclass(frozen=True)
class ChaosConfig:
    bandwidth_mbps: float = 0.0
    rtt_ms: float = 0.0
    jitter_ms: float = 0.0
    drop_probability: float = 0.0
    seed: int = 0
    burst_bytes: int | None = None

    def __post_init__(self) -> None:
        numeric = (self.bandwidth_mbps, self.rtt_ms, self.jitter_ms, self.drop_probability)
        if any(not math.isfinite(value) or value < 0 for value in numeric):
            raise ValueError("chaos values must be finite and nonnegative")
        if self.drop_probability > 1:
            raise ValueError("drop_probability must be in [0, 1]")
        if self.burst_bytes is not None and self.burst_bytes < 1:
            raise ValueError("burst_bytes must be positive")


class ImpairmentModel:
    """Pure seeded decisions plus a reservation-based token bucket."""

    def __init__(self, config: ChaosConfig) -> None:
        self.config = config
        self._random = random.Random(config.seed)
        self._rate_bytes_per_ns = config.bandwidth_mbps / 8_000
        default_burst = max(
            1024 * 1024,
            int(config.bandwidth_mbps * 1_000_000 / 8 * 0.25),
        )
        self.burst_bytes = config.burst_bytes or default_burst
        self._tokens = 0.0
        self._last_ns: int | None = None

    def should_drop(self) -> bool:
        return self._random.random() < self.config.drop_probability

    def next_delay_ns(self) -> int:
        sampled_rtt = max(
            0.0,
            self.config.rtt_ms
            + self._random.uniform(-self.config.jitter_ms, self.config.jitter_ms),
        )
        return int(sampled_rtt / 2 * 1_000_000)

    def acquire(self, nbytes: int, now_ns: int) -> int | None:
        """Reserve bytes and return wait ns; None means permanent oversize rejection."""
        if nbytes < 0:
            raise ValueError("nbytes must be nonnegative")
        if self.config.bandwidth_mbps == 0:
            return 0
        if nbytes > self.burst_bytes:
            return None
        elapsed = 0 if self._last_ns is None else max(0, now_ns - self._last_ns)
        self._last_ns = now_ns
        self._tokens = min(
            float(self.burst_bytes),
            self._tokens + elapsed * self._rate_bytes_per_ns,
        )
        self._tokens -= nbytes
        if self._tokens >= 0:
            return 0
        return math.ceil(-self._tokens / self._rate_bytes_per_ns)


@dataclass(frozen=True)
class ChaosStats:
    forwarded_messages: int = 0
    dropped_messages: int = 0
    delayed_messages: int = 0
    forwarded_bytes: int = 0
    dropped_bytes: int = 0
    frontend_to_backend: int = 0
    backend_to_frontend: int = 0


class ChaosProxy:
    """A ROUTER/DEALER proxy that preserves complete routing envelopes."""

    def __init__(self, config: ChaosConfig = ChaosConfig()) -> None:
        self.config = config
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._ready = threading.Event()
        self._frontend_url: str | None = None
        self._backend_url: str | None = None
        self._error: BaseException | None = None
        self._stats = ChaosStats()
        self._stats_lock = threading.Lock()

    @property
    def frontend_url(self) -> str:
        if self._frontend_url is None:
            raise RuntimeError("proxy has not started")
        return self._frontend_url

    @property
    def backend_url(self) -> str:
        if self._backend_url is None:
            raise RuntimeError("proxy has not started")
        return self._backend_url

    def stats(self) -> ChaosStats:
        with self._stats_lock:
            return replace(self._stats)

    def _update_stats(
        self,
        *,
        direction: str,
        wire_bytes: int,
        forwarded: bool = False,
        dropped: bool = False,
        delayed: bool = False,
    ) -> None:
        with self._stats_lock:
            self._stats = replace(
                self._stats,
                forwarded_messages=self._stats.forwarded_messages + int(forwarded),
                dropped_messages=self._stats.dropped_messages + int(dropped),
                delayed_messages=self._stats.delayed_messages + int(delayed),
                forwarded_bytes=self._stats.forwarded_bytes + (wire_bytes if forwarded else 0),
                dropped_bytes=self._stats.dropped_bytes + (wire_bytes if dropped else 0),
                frontend_to_backend=self._stats.frontend_to_backend
                + int(forwarded and direction == "f2b"),
                backend_to_frontend=self._stats.backend_to_frontend
                + int(forwarded and direction == "b2f"),
            )

    @staticmethod
    def _socket(
        context: zmq.Context[zmq.Socket[bytes]],
        socket_type: int,
    ) -> zmq.Socket[bytes]:
        socket = context.socket(socket_type)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDHWM, 64)
        socket.setsockopt(zmq.RCVHWM, 64)
        socket.setsockopt(zmq.SNDTIMEO, 50)
        socket.setsockopt(zmq.RCVTIMEO, 50)
        socket.setsockopt(zmq.IMMEDIATE, 0)
        socket.setsockopt(zmq.MAXMSGSIZE, MAX_LEGACY_BYTES)
        return socket

    def start(self) -> "ChaosProxy":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="imagezmq-chaos", daemon=True)
        self._thread.start()
        if not self._ready.wait(2):
            self.stop()
            raise RuntimeError("chaos proxy did not initialize")
        if self._error is not None:
            self.stop()
            raise RuntimeError("chaos proxy initialization failed") from self._error
        return self

    def _run(self) -> None:
        context = zmq.Context()
        frontend = self._socket(context, zmq.ROUTER)
        backend = self._socket(context, zmq.DEALER)
        models = {
            "f2b": ImpairmentModel(replace(self.config, seed=self.config.seed + 1)),
            "b2f": ImpairmentModel(replace(self.config, seed=self.config.seed + 2)),
        }
        destinations = {"f2b": backend, "b2f": frontend}
        queue: list[tuple[int, int, str, list[bytes], int]] = []
        sequence = 0
        try:
            frontend_port = frontend.bind_to_random_port("tcp://127.0.0.1")
            backend_port = backend.bind_to_random_port("tcp://127.0.0.1")
            self._frontend_url = f"tcp://127.0.0.1:{frontend_port}"
            self._backend_url = f"tcp://127.0.0.1:{backend_port}"
            poller = zmq.Poller()
            poller.register(frontend, zmq.POLLIN)
            poller.register(backend, zmq.POLLIN)
            self._ready.set()

            def offer(parts: list[bytes], direction: str) -> None:
                nonlocal sequence
                wire_bytes = sum(len(part) for part in parts)
                model = models[direction]
                if model.should_drop():
                    self._update_stats(direction=direction, wire_bytes=wire_bytes, dropped=True)
                    return
                now = monotonic_ns()
                wait_ns = model.acquire(wire_bytes, now)
                if wait_ns is None:
                    self._update_stats(direction=direction, wire_bytes=wire_bytes, dropped=True)
                    return
                due_ns = now + wait_ns + model.next_delay_ns()
                sequence += 1
                heapq.heappush(queue, (due_ns, sequence, direction, parts, wire_bytes))
                if due_ns > now:
                    self._update_stats(
                        direction=direction, wire_bytes=wire_bytes, delayed=True
                    )

            while not self._stop_event.is_set():
                timeout_ms = 10
                if queue:
                    due_in_ms = math.ceil((queue[0][0] - monotonic_ns()) / 1e6)
                    timeout_ms = min(timeout_ms, max(0, due_in_ms))
                events = dict(poller.poll(timeout_ms))
                if events.get(frontend, 0) & zmq.POLLIN:
                    offer(frontend.recv_multipart(), "f2b")
                if events.get(backend, 0) & zmq.POLLIN:
                    offer(backend.recv_multipart(), "b2f")
                now = monotonic_ns()
                while queue and queue[0][0] <= now:
                    _, _, direction, parts, wire_bytes = heapq.heappop(queue)
                    try:
                        destinations[direction].send_multipart(parts, zmq.NOBLOCK)
                    except zmq.Again:
                        self._update_stats(
                            direction=direction, wire_bytes=wire_bytes, dropped=True
                        )
                    else:
                        self._update_stats(
                            direction=direction, wire_bytes=wire_bytes, forwarded=True
                        )
                    now = monotonic_ns()
        except BaseException as exc:
            self._error = exc
            self._ready.set()
        finally:
            frontend.close(0)
            backend.close(0)
            context.term()
            self._ready.set()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(3)
            if thread.is_alive():
                raise RuntimeError("chaos proxy did not stop")

    def __enter__(self) -> "ChaosProxy":
        return self.start()

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.stop()


class HubOutageController:
    """Invoke stop/start callbacks at a deterministic monotonic separation."""

    def __init__(
        self,
        *,
        stop_callback: Callable[[], None],
        start_callback: Callable[[], None],
        duration_ms: int,
    ) -> None:
        if duration_ms < 0:
            raise ValueError("duration_ms must be nonnegative")
        self.stop_callback = stop_callback
        self.start_callback = start_callback
        self.duration_ms = duration_ms
        self.outage_started_ns: int | None = None
        self._cancelled = threading.Event()
        self._completed = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def start(self) -> int:
        if self._thread is not None:
            raise RuntimeError("outage controller can only start once")
        self.outage_started_ns = monotonic_ns()
        self.stop_callback()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self.outage_started_ns

    def _run(self) -> None:
        try:
            if not self._cancelled.wait(self.duration_ms / 1000):
                self.start_callback()
        except BaseException as exc:
            self._error = exc
        finally:
            self._completed.set()

    def wait(self, timeout: float | None = None) -> bool:
        completed = self._completed.wait(timeout)
        if completed and self._error is not None:
            raise RuntimeError("outage start callback failed") from self._error
        return completed

    def cancel(self) -> None:
        self._cancelled.set()
        self._completed.set()
