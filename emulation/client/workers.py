"""Multiprocessing workers owned by the client runtime."""

from __future__ import annotations

import multiprocessing as mp
import queue
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable

from emulation.client.timing import now_ms

MP_CONTEXT = mp.get_context("spawn")
DEFAULT_PRELOAD_TIMEOUT_SEC = 60.0


@dataclass
class QueueWorker:
    """A worker process with a queue reserved for a future task handler."""

    name: str
    process: mp.Process
    inbox: mp.Queue[Any]
    submitted_tasks: int = 0
    dropped_tasks: int = 0
    control_inbox: mp.Queue[Any] | None = None
    _metrics_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _submit_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def submit(self, task: dict[str, Any]) -> dict[str, Any] | None:
        """Keep controls reliable and replace only queued frame updates."""
        with self._submit_lock:
            return self._submit(task)

    def _submit(self, task: dict[str, Any]) -> dict[str, Any] | None:
        if not self.process.is_alive():
            raise RuntimeError(f"worker {self.name!r} is not running")
        if self.control_inbox is not None and task.get("task_name") != "update":
            self.control_inbox.put_nowait(task)
            with self._metrics_lock:
                self.submitted_tasks += 1
            return None
        dropped_task = None
        while True:
            try:
                self.inbox.put_nowait(task)
                with self._metrics_lock:
                    self.submitted_tasks += 1
                return dropped_task
            except queue.Full:
                try:
                    dropped_task = self.inbox.get_nowait()
                except queue.Empty:
                    continue
                if dropped_task is not None:
                    with self._metrics_lock:
                        self.dropped_tasks += 1

    def metrics(self) -> dict[str, int]:
        """Return cumulative queue activity without relying on qsize()."""
        with self._metrics_lock:
            return {
                "submitted_tasks": self.submitted_tasks,
                "dropped_tasks": self.dropped_tasks,
            }

    def stop(self, timeout: float = 5.0) -> None:
        """Request a graceful shutdown, then force termination if needed."""
        try:
            if self.process.is_alive():
                try:
                    shutdown_inbox = self.control_inbox if self.control_inbox is not None else self.inbox
                    shutdown_inbox.put(None, timeout=timeout)
                except queue.Full:
                    pass
            self.process.join(timeout=timeout)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=timeout)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1.0)
        finally:
            for inbox in (self.inbox, self.control_inbox):
                if inbox is None:
                    continue
                try:
                    # The consumer has exited; remaining updates must not block
                    # shutdown while the feeder waits for pipe space.
                    inbox.cancel_join_thread()
                    inbox.close()
                except (OSError, ValueError, queue.Full):
                    pass


def create_queue(maxsize: int) -> mp.Queue[Any]:
    if maxsize < 0:
        raise ValueError("queue maxsize cannot be negative")
    return MP_CONTEXT.Queue(maxsize=maxsize)


def start_queue_worker(
    name: str,
    maxsize: int,
    result_queue: mp.Queue[Any],
    handler_path: str,
    preload_handler_path: str | None = None,
    preload_payload: dict[str, Any] | None = None,
    reliable_controls: bool = False,
) -> QueueWorker:
    """Start a worker and wait for its optional stage preload to finish."""
    if maxsize < 0:
        raise ValueError("worker queue maxsize cannot be negative")

    inbox = create_queue(maxsize)
    control_inbox = create_queue(0) if reliable_controls else None
    ready_queue = create_queue(1) if preload_handler_path is not None else None
    process = MP_CONTEXT.Process(
        target=_wait_for_stop,
        name=name,
        args=(handler_path, inbox, result_queue, preload_handler_path, preload_payload, ready_queue, control_inbox),
        daemon=True,
    )
    process.start()
    worker = QueueWorker(name=name, process=process, inbox=inbox, control_inbox=control_inbox)
    if ready_queue is not None:
        try:
            status = ready_queue.get(timeout=DEFAULT_PRELOAD_TIMEOUT_SEC)
        except queue.Empty as error:
            worker.stop()
            raise RuntimeError(f"worker {name!r} preload timed out") from error
        try:
            if not isinstance(status, dict) or not status.get("ok", False):
                message = "unknown preload failure"
                if isinstance(status, dict):
                    message = str(status.get("error", message))
                raise RuntimeError(f"worker {name!r} preload failed: {message}")
        except Exception:
            worker.stop()
            raise
        finally:
            ready_queue.close()
            ready_queue.join_thread()
    return worker


def _wait_for_stop(
    handler_path: str,
    inbox: mp.Queue[Any],
    outbox: mp.Queue[Any],
    preload_handler_path: str | None,
    preload_payload: dict[str, Any] | None,
    ready_queue: mp.Queue[Any] | None,
    control_inbox: mp.Queue[Any] | None = None,
) -> None:
    module_name, function_name = handler_path.rsplit(":", maxsplit=1)
    module = __import__(module_name, fromlist=[function_name])
    handler = getattr(module, function_name)
    if not callable(handler):
        raise TypeError(f"worker handler is not callable: {handler_path}")
    if preload_handler_path is not None:
        try:
            preload_handler = _load_handler(preload_handler_path)
            if preload_payload is None:
                preload_handler()
            else:
                preload_handler(preload_payload)
        except BaseException as error:
            if ready_queue is not None:
                ready_queue.put({"ok": False, "error": str(error)})
            return
    if ready_queue is not None:
        ready_queue.put({"ok": True})
    try:
        while True:
            if control_inbox is None:
                task = inbox.get()
            else:
                try:
                    task = control_inbox.get_nowait()
                except queue.Empty:
                    # A bounded wait lets controls wake an otherwise idle worker
                    # without sharing the frame queue's replacement policy.
                    try:
                        task = inbox.get(timeout=0.05)
                    except queue.Empty:
                        continue
            if task is None:
                return
            try:
                use_breakdown = _use_timing_breakdown(task)
                started_ms = now_ms() if use_breakdown else None
                result = handler(task)
                message = {"ok": True, "task": task, "result": result}
                if use_breakdown:
                    message.update(
                        {
                            "worker_started_ms": started_ms,
                            "worker_finished_ms": now_ms(),
                            "worker_result_enqueued_ms": now_ms(),
                        }
                    )
                outbox.put(message)
            except Exception as error:
                message = {"ok": False, "task": task, "error": str(error)}
                if _use_timing_breakdown(task):
                    message.update(
                        {
                            "worker_finished_ms": now_ms(),
                            "worker_result_enqueued_ms": now_ms(),
                        }
                    )
                outbox.put(message)
    finally:
        cleanup = getattr(module, "close_worker_resources", None)
        if callable(cleanup):
            cleanup()


def _load_handler(handler_path: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    module_name, function_name = handler_path.rsplit(":", maxsplit=1)
    module = __import__(module_name, fromlist=[function_name])
    handler = getattr(module, function_name)
    if not callable(handler):
        raise TypeError(f"worker handler is not callable: {handler_path}")
    return handler


def _use_timing_breakdown(task: Any) -> bool:
    if not isinstance(task, dict):
        return False
    return bool(task.get("use_breakdown", False))
