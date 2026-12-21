"""Thread-safe queues that retain only the newest streaming frames."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import queue
import threading
import time
from typing import Generic, TypeVar


T = TypeVar("T")


class LatestFrameQueue(Generic[T]):
    """Keep bounded frame backlog while preserving stream-control messages.

    ``put_control`` is used for stream lifecycle messages such as ``stream.open``
    and shutdown sentinels. ``put_latest`` is used for frame data and discards
    the oldest queued frame when the configured capacity is reached.
    With ``ack_key``, the next frame stays queued until ``acknowledge`` matches
    the previously dequeued frame. Controls always bypass this ACK gate.
    """

    def __init__(
        self,
        maxsize: int,
        ack_key: Callable[[T], str] | None = None,
    ) -> None:
        if maxsize <= 0:
            raise ValueError("latest frame queue maxsize must be greater than zero")
        self._maxsize = maxsize
        self._controls: deque[T] = deque()
        self._frames: deque[T] = deque()
        self._condition = threading.Condition()
        self._ack_key = ack_key
        self._pending_ack: str | None = None

    def acknowledge(self, key: str) -> None:
        """Allow the next frame after the current frame's matching ACK."""
        with self._condition:
            if self._pending_ack == key:
                self._pending_ack = None
                self._condition.notify_all()

    def put_control(self, item: T) -> None:
        with self._condition:
            self._controls.append(item)
            self._condition.notify()

    def put_latest(self, item: T) -> T | None:
        """Append an item, returning the older frame discarded for capacity."""
        with self._condition:
            dropped = None
            if len(self._frames) == self._maxsize:
                dropped = self._frames.popleft()
            self._frames.append(item)
            self._condition.notify()
            return dropped

    def put_reliable(self, item: T) -> None:
        """Queue an item without latest-frame replacement."""
        self.put_control(item)

    def get(self, timeout: float | None = None) -> T:
        with self._condition:
            if timeout is None:
                while not self._controls and not (self._frames and self._pending_ack is None):
                    self._condition.wait()
            else:
                deadline = time.monotonic() + timeout
                while not self._controls and not (self._frames and self._pending_ack is None):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty
                    self._condition.wait(remaining)
            if self._controls:
                return self._controls.popleft()
            item = self._frames.popleft()
            if self._ack_key is not None:
                self._pending_ack = self._ack_key(item)
            return item
