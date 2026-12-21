"""Readiness barrier for starting one edge experiment."""

from __future__ import annotations

import threading


class ExperimentStartBarrier:
    """Start only after every configured client has registered as ready."""

    def __init__(self, client_ids: set[str]) -> None:
        self._client_ids = frozenset(client_ids)
        self._connected_clients: set[str] = set()
        self._ready_clients: set[str] = set()
        self._started = threading.Event()
        self._lock = threading.Lock()

    def register_connection(self, client_id: str) -> bool:
        """Record a client connection and report whether it is newly observed."""
        with self._lock:
            if client_id not in self._client_ids or client_id in self._connected_clients:
                return False
            self._connected_clients.add(client_id)
            return True

    def register_ready(self, client_id: str) -> tuple[int, int, bool]:
        """Record readiness and return ``(ready, expected, started_now)``."""
        with self._lock:
            if client_id not in self._client_ids:
                raise ValueError(f"unknown client_id: {client_id!r}")
            was_started = self._started.is_set()
            self._ready_clients.add(client_id)
            if self._ready_clients == self._client_ids:
                self._started.set()
            return len(self._ready_clients), len(self._client_ids), not was_started and self._started.is_set()

    def wait_for_start(self, timeout: float) -> bool:
        """Wait until all configured clients are ready."""
        return self._started.wait(timeout)

    def status(self) -> dict[str, object]:
        """Return a snapshot suitable for the control status response."""
        with self._lock:
            return {
                "connected_clients": sorted(self._connected_clients),
                "ready_clients": sorted(self._ready_clients),
                "expected_clients": sorted(self._client_ids),
                "started": self._started.is_set(),
            }
