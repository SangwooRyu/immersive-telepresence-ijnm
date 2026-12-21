"""Participant-scoped Edge workers with preload and lazy creation support."""

from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
from typing import Callable, Iterable

from emulation.client.workers import QueueWorker, create_queue, start_queue_worker
from common.config import ClientConfig


PIPELINES = ("self", "peer", "personalization")


@dataclass(frozen=True)
class _WorkerSpec:
    handler_path: str
    preload_handler_path: str


WORKER_SPECS = {
    "self": _WorkerSpec("emulation.edge.tasks:run_self_task", "emulation.edge.tasks:preload_self_pipeline"),
    "peer": _WorkerSpec("emulation.edge.tasks:run_peer_task", "emulation.edge.tasks:preload_peer_pipeline"),
    "personalization": _WorkerSpec("emulation.edge.tasks:run_personalization_task", "emulation.edge.tasks:preload_personalization_pipeline"),
}


@dataclass
class _WorkerState:
    workers: dict[tuple[str, str], QueueWorker] = field(default_factory=dict)
    result_queue: object | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)


class EdgeWorkerRegistry:
    """Own one self, peer, and personalization worker per participating client."""

    def __init__(
        self,
        clients: Iterable[ClientConfig],
        queue_maxsize: int,
        preload_pipelines: Iterable[str],
        worker_factory: Callable[..., QueueWorker] = start_queue_worker,
    ) -> None:
        self._clients = {client.client_id: client for client in clients}
        self._queue_maxsize = queue_maxsize
        self._preload_pipelines = _validated_pipelines(preload_pipelines)
        self._worker_factory = worker_factory
        self._state = _WorkerState()

    def preload(self) -> None:
        try:
            for pipeline_name in self._preload_pipelines:
                for client_id in self._clients:
                    self.ensure_worker(client_id, pipeline_name)
        except Exception:
            self.stop()
            raise

    def ensure_worker(self, client_id: str, pipeline_name: str) -> QueueWorker:
        client = self._client(client_id)
        spec = _worker_spec(pipeline_name)
        key = (pipeline_name, client_id)
        with self._state.lock:
            if key in self._state.workers:
                return self._state.workers[key]
            worker = self._worker_factory(
                name=f"edge-{client_id}-{pipeline_name}-worker",
                maxsize=_worker_queue_maxsize(pipeline_name, self._queue_maxsize),
                result_queue=self._result_queue(),
                handler_path=spec.handler_path,
                reliable_controls=pipeline_name == "personalization",
                preload_handler_path=spec.preload_handler_path,
                preload_payload=_preload_payload(
                    pipeline_name,
                    client,
                    self._result_queue(),
                ),
            )
            self._state.workers[key] = worker
            return worker

    def worker_count(self) -> int:
        with self._state.lock:
            return len(self._state.workers)

    def ready_worker(self, client_id: str, pipeline_name: str) -> QueueWorker:
        """Return a preloaded worker without creating one from incoming data."""
        self._client(client_id)
        _worker_spec(pipeline_name)
        key = (pipeline_name, client_id)
        with self._state.lock:
            try:
                return self._state.workers[key]
            except KeyError as error:
                raise RuntimeError(
                    f"Edge {pipeline_name} worker for {client_id!r} is not ready"
                ) from error

    def submit_self_task(self, client_id: str, task: dict[str, object]) -> None:
        """Submit a self frame to its ready participant worker inbox."""
        self.ready_worker(client_id, "self").submit(task)

    def submit_peer_task(self, client_id: str, task: dict[str, object]) -> None:
        """Submit Session-forwarded peer motion to its ready rendering worker."""
        self.ready_worker(client_id, "peer").submit(task)

    def submit_personalization_task(self, client_id: str, task: dict[str, object]) -> None:
        """Submit a complete personalization input to its ready owner worker."""
        self.ready_worker(client_id, "personalization").submit(task)

    def receive_result(self, timeout: float) -> dict[str, object]:
        """Return one completed worker result for Edge Runtime routing."""
        with self._state.lock:
            result_queue = self._state.result_queue
        if result_queue is None:
            raise queue.Empty
        return result_queue.get(timeout=timeout)

    def stop(self) -> None:
        with self._state.lock:
            workers = tuple(self._state.workers.values())
            result_queue = self._state.result_queue
            self._state.workers.clear()
            self._state.result_queue = None
        for worker in workers:
            worker.stop()
        if result_queue is not None:
            result_queue.close()
            result_queue.join_thread()

    def _client(self, client_id: str) -> ClientConfig:
        try:
            return self._clients[client_id]
        except KeyError as error:
            raise ValueError(f"unknown Edge worker client: {client_id!r}") from error

    def _result_queue(self):
        if self._state.result_queue is None:
            self._state.result_queue = create_queue(0)
        return self._state.result_queue

def _validated_pipelines(pipelines: Iterable[str]) -> tuple[str, ...]:
    values = tuple(pipelines)
    if len(values) != len(set(values)):
        raise ValueError("runtime.edge_preload must not contain duplicates")
    for pipeline_name in values:
        _worker_spec(pipeline_name)
    return values


def _worker_spec(pipeline_name: str) -> _WorkerSpec:
    try:
        return WORKER_SPECS[pipeline_name]
    except KeyError as error:
        raise ValueError(
            f"runtime.edge_preload must contain only: {', '.join(PIPELINES)}; got {pipeline_name!r}"
        ) from error


def _preload_payload(
    pipeline_name: str,
    client: ClientConfig,
    result_queue: object,
) -> dict[str, object] | None:
    if pipeline_name == "self":
        return {"client_id": client.client_id}
    if pipeline_name == "peer":
        return {"client_id": client.client_id, "data_root": client.data_root}
    if pipeline_name == "personalization":
        return {
            "client_id": client.client_id,
            "training_event_queue": result_queue,
        }
    return None


def _worker_queue_maxsize(pipeline_name: str, default_maxsize: int) -> int:
    """Peer scheduling owns peer backpressure before the worker inbox."""
    return 0 if pipeline_name == "peer" else default_maxsize
