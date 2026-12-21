"""Edge runtime lifecycle for offload and data processing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import Callable

from common.config import EdgeRuntimeConfig
from emulation.edge.grpc_server import EdgeGrpcServers
from emulation.edge.orchestrator import GlobalOrchestrator
from emulation.edge.pipelines import EdgePeerSchedulers
from emulation.edge.resource_monitor import ResourceMonitor
from emulation.edge.session_client import EdgeSessionConnection
from emulation.edge.workers import EdgeWorkerRegistry
from emulation.common import StreamMessage, now_ms
from emulation.common.placement import Placement


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _WorkerResultRelay:
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


@dataclass
class _SessionMotionRelay:
    """Receive Session-directed peer motion for Edge rendering workers."""

    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


@dataclass
class _PersonalizationTrainingState:
    """Latest completed training iteration for each Edge personalization owner."""

    iterations: dict[str, int] = field(default_factory=dict)
    last_export_times: dict[str, float] = field(default_factory=dict)
    last_synced_iterations: dict[str, int] = field(default_factory=dict)
    avatar_versions: dict[str, int] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)

    def record(self, client_id: str, training_iteration: int) -> None:
        with self.lock:
            previous = self.iterations.get(client_id, -1)
            if training_iteration > previous:
                self.iterations[client_id] = training_iteration

    def snapshot(self) -> dict[str, int]:
        with self.lock:
            return dict(self.iterations)

    def set_avatar_version_floor(self, client_id: str, avatar_version: int) -> None:
        """Continue the source avatar's client-issued version sequence at Edge."""
        with self.lock:
            self.avatar_versions[client_id] = max(
                self.avatar_versions.get(client_id, 0),
                avatar_version,
            )

    def avatar_version(self, client_id: str) -> int:
        """Return the latest source avatar version issued by Edge."""
        with self.lock:
            return self.avatar_versions.get(client_id, 0)

    def should_export(self, client_id: str, training_iteration: int, interval_sec: float) -> bool:
        now = time.monotonic()
        with self.lock:
            if training_iteration <= self.last_synced_iterations.get(client_id, -1):
                return False
            if now - self.last_export_times.get(client_id, 0.0) < interval_sec:
                return False
            self.last_export_times[client_id] = now
            return True

    def complete_export(self, client_id: str, training_iteration: int) -> int:
        with self.lock:
            self.last_synced_iterations[client_id] = training_iteration
            version = self.avatar_versions.get(client_id, 0) + 1
            self.avatar_versions[client_id] = version
            return version


class EdgeRuntime:
    """Long-lived Edge state for offload/data work in one experiment."""

    def __init__(self, config: EdgeRuntimeConfig) -> None:
        self.config = config
        telemetry = dict(config.defaults.get("telemetry", {}))
        runtime = dict(config.defaults.get("runtime", {}))
        policy_config = runtime.get("edge_policy", {})
        if not isinstance(policy_config, dict):
            raise ValueError("runtime.edge_policy must be an object")
        self.output_dir = _create_output_dir(config, runtime)
        self.resource_monitor = ResourceMonitor(
            client_window_size=int(telemetry.get("edge_telemetry_window_size", 5)),
            log_interval_sec=float(runtime.get("resource_log_interval_sec", 5.0)),
            telemetry_path=(self.output_dir / "metrics.jsonl") if self.output_dir else None,
            telemetry_interval_sec=float(telemetry.get("client_telemetry_interval_sec", 1.0)),
        )
        queue_maxsize = int(dict(config.defaults.get("queues", {})).get("maxsize", 1))
        self.worker_registry = EdgeWorkerRegistry(
            clients=config.server.clients,
            queue_maxsize=queue_maxsize,
            preload_pipelines=_edge_preload_pipelines(runtime),
        )
        self._peer_schedulers = EdgePeerSchedulers(
            (client.client_id for client in config.server.clients),
            queue_maxsize,
            self.worker_registry.submit_peer_task,
        )
        self.orchestrator = GlobalOrchestrator(
            policy_config,
            self.worker_registry,
            resource_monitor=self.resource_monitor,
            dqn_config=dict(config.defaults.get("dqn", {})),
            client_ids=tuple(client.client_id for client in config.server.clients),
        )
        self.grpc_servers = EdgeGrpcServers(
            config,
            self._record_client_telemetry,
            self.resource_monitor.record_uplink_bytes,
            self.orchestrator.decide_placement,
            self._submit_offload_message,
        )
        session = config.server.session
        self.session_connection: EdgeSessionConnection | None = None
        self.avatar_connection: EdgeSessionConnection | None = None
        if "host" in session and "session_port" in session:
            session_target = f"{session['host']}:{session['session_port']}"
            self.session_connection = EdgeSessionConnection(
                target=session_target,
                experiment_id=config.server.experiment_id,
                stream_queue_maxsize=int(config.defaults["queues"]["maxsize"]),
            )
            self.avatar_connection = EdgeSessionConnection(
                target=session_target,
                experiment_id=config.server.experiment_id,
                stream_queue_maxsize=int(config.defaults["queues"]["maxsize"]),
                stream_method="AvatarStream",
                open_message_type="stream.open.edge_avatar",
            )
        self.stop_event = threading.Event()
        self._result_relay = _WorkerResultRelay()
        self._session_motion_relay = _SessionMotionRelay()
        self._personalization_training = _PersonalizationTrainingState()
        self.is_running = False

    @property
    def endpoints(self) -> dict[str, str]:
        """Return the data endpoint currently owned by Edge."""
        return self.grpc_servers.endpoints

    def start(self, on_communication_ready: Callable[[], None] | None = None) -> None:
        """Open the data endpoint."""
        if self.is_running:
            return
        self.stop_event.clear()
        try:
            self.grpc_servers.start()
            if self.session_connection is not None:
                self.session_connection.start()
            if getattr(self, "avatar_connection", None) is not None:
                self.avatar_connection.start()
            if on_communication_ready is not None:
                on_communication_ready()
            self.worker_registry.preload()
            self._start_worker_result_relay()
            self._start_session_motion_relay()
            self.is_running = True
        except Exception:
            self._stop_worker_result_relay()
            self._stop_session_motion_relay()
            if getattr(self, "avatar_connection", None) is not None:
                self.avatar_connection.stop()
            if self.session_connection is not None:
                self.session_connection.stop()
            self.grpc_servers.stop()
            self.worker_registry.stop()
            raise

    def stop(self) -> None:
        """Stop the data endpoint before terminating future offload work."""
        self.stop_event.set()
        self._stop_worker_result_relay()
        self._stop_session_motion_relay()
        if getattr(self, "avatar_connection", None) is not None:
            self.avatar_connection.stop()
        if self.session_connection is not None:
            self.session_connection.stop()
        self.grpc_servers.stop()
        self.worker_registry.stop()
        self.resource_monitor.stop()
        self.resource_monitor.close()
        self.is_running = False

    def start_resource_monitor(self) -> None:
        """Begin Edge resource logging after the experiment start barrier opens."""
        if not self.is_running:
            raise RuntimeError("Edge runtime must be running before resource logging starts")
        self.resource_monitor.start()

    def set_session_placement_updater(
        self,
        updater: Callable[[str, Placement], None] | None,
    ) -> None:
        """Pass ready placement decisions to the Session runtime."""
        self.orchestrator.set_session_placement_updater(updater)

    def session_quality_summary(self) -> str:
        """Return the all-window quality summary for the completed experiment."""
        return self.resource_monitor.format_session_quality_summary()

    def _record_client_telemetry(
        self,
        client_id: str,
        telemetry: dict[str, object],
        session_id: str,
    ) -> dict[str, int | str]:
        return self.resource_monitor.record_client_telemetry(
            client_id,
            telemetry,
            session_id,
        )

    def _submit_offload_message(self, message: StreamMessage) -> None:
        """Route one Client-to-Edge self input to its participant worker."""
        if message.message_type == "stream.open.offload":
            return
        if message.message_type == "personalization.offload":
            self.worker_registry.submit_personalization_task(
                message.sender_id,
                _personalization_worker_task(message),
            )
            return
        if message.message_type == "personalization.state_import":
            avatar_version = message.payload.get("avatar_version")
            self._personalization_training.set_avatar_version_floor(
                message.sender_id,
                avatar_version,
            )
            self.worker_registry.submit_personalization_task(
                message.sender_id,
                {
                    "pipeline_name": "personalization",
                    "task_name": "state_import",
                    "client_id": message.sender_id,
                    "avatar_state_bytes": message.payload.get("avatar_state_bytes"),
                },
            )
            return
        if message.message_type != "self.offload":
            raise ValueError(f"unsupported offload message: {message.message_type!r}")

        task = _self_worker_task(message)
        self.worker_registry.submit_self_task(message.sender_id, task)

    def _start_worker_result_relay(self) -> None:
        if self._result_relay.thread is not None and self._result_relay.thread.is_alive():
            return
        self._result_relay.stop_event.clear()
        self._result_relay.thread = threading.Thread(
            target=self._run_worker_result_relay,
            name="edge-worker-result-relay",
            daemon=True,
        )
        self._result_relay.thread.start()

    def _stop_worker_result_relay(self) -> None:
        self._result_relay.stop_event.set()
        if self._result_relay.thread is not None:
            self._result_relay.thread.join(timeout=1.0)
            self._result_relay.thread = None

    def _start_session_motion_relay(self) -> None:
        if self.session_connection is None or not hasattr(self.session_connection, "receive"):
            return
        if not hasattr(self, "_session_motion_relay"):
            self._session_motion_relay = _SessionMotionRelay()
        if (
            self._session_motion_relay.thread is not None
            and self._session_motion_relay.thread.is_alive()
        ):
            return
        self._session_motion_relay.stop_event.clear()
        self._session_motion_relay.thread = threading.Thread(
            target=self._run_session_motion_relay,
            name="edge-session-motion-relay",
            daemon=True,
        )
        self._session_motion_relay.thread.start()

    def _stop_session_motion_relay(self) -> None:
        if not hasattr(self, "_session_motion_relay"):
            return
        self._session_motion_relay.stop_event.set()
        if self._session_motion_relay.thread is not None:
            self._session_motion_relay.thread.join(timeout=1.0)
            self._session_motion_relay.thread = None

    def _run_session_motion_relay(self) -> None:
        assert self.session_connection is not None
        while not self._session_motion_relay.stop_event.is_set():
            try:
                message = self.session_connection.receive(timeout=0.05)
            except queue.Empty:
                continue
            if message.message_type == "motion.frame":
                if isinstance(message.payload.get("target_client_id"), str):
                    self._submit_session_peer_motion(message)
            elif message.message_type == "avatar.sync":
                self._submit_session_peer_avatar(message)

    def _submit_session_peer_motion(self, message: StreamMessage) -> None:
        """Place a Session-selected peer frame into its rendering worker inbox."""
        if message.message_type != "motion.frame":
            return
        target_client_id = message.payload.get("target_client_id")
        if not isinstance(target_client_id, str) or not target_client_id:
            return
        self._peer_schedulers.submit_motion(
            {
                "pipeline_name": "peer",
                "task_name": "rendering",
                "target_client_id": target_client_id,
                "owner_client_id": target_client_id,
                "rendering_client_id": message.sender_id,
                "session_id": message.session_id,
                "frame_idx": message.payload["frame_idx"],
                "avatar_id": message.payload["avatar_id"],
                "motion": message.payload["motion"],
                "timestamps": message.payload["timestamps"],
            }
        )

    def _submit_session_peer_avatar(self, message: StreamMessage) -> None:
        """Load a Session-selected peer avatar into its owner worker."""
        target_client_id = message.payload.get("target_client_id")
        avatar_state_bytes = message.payload.get("avatar_state_bytes")
        if not isinstance(target_client_id, str) or not target_client_id:
            raise ValueError("Edge peer avatar requires payload.target_client_id")
        if not isinstance(avatar_state_bytes, bytes):
            raise ValueError("Edge peer avatar requires payload.avatar_state_bytes")
        self.worker_registry.submit_peer_task(
            target_client_id,
            {
                "pipeline_name": "peer",
                "task_name": "avatar_load",
                "target_client_id": target_client_id,
                "owner_client_id": target_client_id,
                "rendering_client_id": message.sender_id,
                "avatar_id": message.payload.get("avatar_id", ""),
                "avatar_version": message.payload["avatar_version"],
                "avatar_state_bytes": avatar_state_bytes,
                "avatar_load_request_id": message.payload.get("avatar_load_request_id", ""),
            },
        )

    def _run_worker_result_relay(self) -> None:
        config = getattr(self, "config", None)
        defaults = config.defaults if config is not None else {}
        poll_interval_sec = float(
            dict(defaults.get("queues", {})).get("result_poll_interval_sec", 0.005)
        )
        while not self._result_relay.stop_event.is_set():
            try:
                worker_result = self.worker_registry.receive_result(timeout=poll_interval_sec)
            except queue.Empty:
                continue
            self._record_personalization_training_completed(worker_result)
            self._peer_schedulers.handle_worker_result(worker_result)
            self._publish_self_motion_result(worker_result)
            self._submit_edge_personalization_input_safely(worker_result)
            self._publish_peer_avatar_load_result(worker_result)
            self._publish_peer_render_result(worker_result)
            self._publish_personalization_state_export(worker_result)
            self._publish_personalization_avatar_export(worker_result)

    def _record_personalization_training_completed(
        self,
        worker_result: dict[str, object],
    ) -> None:
        """Keep the last actual Edge personalization completion per owner."""
        if not worker_result.get("ok", False):
            return
        task = worker_result.get("task")
        result = worker_result.get("result")
        if (
            not isinstance(task, dict)
            or task.get("pipeline_name") != "personalization"
            or task.get("task_name") != "training_completed"
            or not isinstance(result, dict)
        ):
            return
        client_id = result.get("client_id")
        training_iteration = result.get("training_iteration")
        if (
            not isinstance(client_id, str)
            or not client_id
            or not isinstance(training_iteration, int)
            or isinstance(training_iteration, bool)
        ):
            return
        self._personalization_training.record(client_id, training_iteration)
        runtime = dict(self.config.defaults.get("runtime", {}))
        interval_sec = float(runtime.get("avatar_sync_interval_sec", 10.0))
        if interval_sec <= 0:
            raise ValueError("runtime.avatar_sync_interval_sec must be greater than zero")
        if not self._personalization_training.should_export(
            client_id,
            training_iteration,
            interval_sec,
        ):
            return
        self.worker_registry.submit_personalization_task(
            client_id,
            {
                "pipeline_name": "personalization",
                "task_name": "avatar_export",
                "client_id": client_id,
                "avatar_id": self._avatar_id(client_id),
            },
        )

    def _publish_personalization_avatar_export(
        self,
        worker_result: dict[str, object],
    ) -> None:
        """Forward one completed Edge avatar export through AvatarStream."""
        if not worker_result.get("ok", False) or self.avatar_connection is None:
            return
        task = worker_result.get("task")
        result = worker_result.get("result")
        if (
            not isinstance(task, dict)
            or task.get("pipeline_name") != "personalization"
            or task.get("task_name") != "avatar_export"
            or not isinstance(result, dict)
        ):
            return
        avatar_state_bytes = result.get("avatar_state_bytes")
        training_iteration = result.get("training_iteration")
        client_id = task.get("client_id")
        avatar_id = task.get("avatar_id")
        if (
            not isinstance(avatar_state_bytes, bytes)
            or not isinstance(training_iteration, int)
            or not isinstance(client_id, str)
            or not isinstance(avatar_id, str)
        ):
            return
        version = self._personalization_training.complete_export(client_id, training_iteration)
        self.avatar_connection.send_control(
            StreamMessage(
                message_type="avatar.sync",
                sender_id="edge",
                session_id=self.config.server.experiment_id,
                payload={
                    "source_client_id": client_id,
                    "avatar_id": avatar_id,
                    "avatar_version": version,
                    "training_iteration": training_iteration,
                    "avatar_state_bytes": avatar_state_bytes,
                },
            )
        )

    def _publish_personalization_state_export(
        self,
        worker_result: dict[str, object],
    ) -> None:
        """Return a resumable Edge personalization snapshot to its owner."""
        if not worker_result.get("ok", False):
            return
        task = worker_result.get("task")
        result = worker_result.get("result")
        if (
            not isinstance(task, dict)
            or task.get("pipeline_name") != "personalization"
            or task.get("task_name") != "state_export"
            or not isinstance(result, dict)
        ):
            return
        avatar_state_bytes = result.get("avatar_state_bytes")
        training_iteration = result.get("training_iteration")
        client_id = task.get("client_id")
        if not isinstance(avatar_state_bytes, bytes):
            return
        avatar_version = self._personalization_training.avatar_version(client_id)
        self.grpc_servers.send_offload_result(
            client_id,
            StreamMessage(
                message_type="personalization.state_import",
                sender_id="edge",
                session_id=self.config.server.experiment_id,
                payload={
                    "avatar_state_bytes": avatar_state_bytes,
                    "avatar_version": avatar_version,
                    "training_iteration": training_iteration,
                },
            ),
        )
        self.worker_registry.submit_personalization_task(
            client_id,
            {
                "pipeline_name": "personalization",
                "task_name": "deactivate",
                "client_id": client_id,
            },
        )

    def _avatar_id(self, client_id: str) -> str:
        for client in self.config.server.clients:
            if client.client_id == client_id:
                return client.avatar_id
        raise ValueError(f"unknown Edge avatar client: {client_id!r}")

    def _publish_self_motion_result(self, worker_result: dict[str, object]) -> None:
        """Forward one completed Edge self motion result through Session."""
        if not worker_result.get("ok", False):
            return
        task = worker_result.get("task")
        result = worker_result.get("result")
        if not isinstance(task, dict) or task.get("pipeline_name") != "self":
            return
        if not isinstance(result, dict):
            return
        motion = result.get("motion") if task.get("task_name") == "landmark" else result
        if not isinstance(motion, dict):
            return
        frame = task.get("frame")
        if not isinstance(frame, dict):
            return
        timestamps = frame.get("timestamps")
        if not isinstance(timestamps, dict):
            return
        if self.session_connection is None:
            return
        self.session_connection.send(
            StreamMessage(
                message_type="motion.frame",
                sender_id="edge",
                session_id=str(task["session_id"]),
                payload={
                    "source_client_id": str(task["client_id"]),
                    "frame_idx": frame["frame_idx"],
                    "avatar_id": str(task["avatar_id"]),
                    "motion": motion,
                    "timestamps": {**timestamps, "edge_self_completed_ms": now_ms()},
                },
            )
        )

    def _submit_edge_personalization_input(self, worker_result: dict[str, object]) -> None:
        """Keep a self-offloaded image and its Edge motion in the same Edge owner."""
        if not worker_result.get("ok", False):
            return
        task = worker_result.get("task")
        result = worker_result.get("result")
        if not isinstance(task, dict) or task.get("pipeline_name") != "self":
            return
        if not task.get("personalization_at_edge"):
            return
        motion = (
            result.get("motion")
            if task.get("task_name") == "landmark" and isinstance(result, dict)
            else result
        )
        frame = task.get("frame")
        if not isinstance(motion, dict) or not isinstance(frame, dict):
            return
        payload = frame.get("payload")
        if not isinstance(payload, dict) or not isinstance(payload.get("image_bytes"), bytes):
            return
        self.worker_registry.submit_personalization_task(
            str(task["client_id"]),
            {
                "pipeline_name": "personalization",
                "task_name": "update",
                "client_id": task["client_id"],
                "frame_idx": frame["frame_idx"],
                "image_bytes": payload["image_bytes"],
                "motion": motion,
            },
        )

    def _submit_edge_personalization_input_safely(
        self,
        worker_result: dict[str, object],
    ) -> None:
        """Keep background personalization failures from stopping self delivery."""
        try:
            self._submit_edge_personalization_input(worker_result)
        except Exception as error:
            print(
                f"[Edge] Personalization input was not submitted: {error}",
                flush=True,
            )

    def _publish_peer_avatar_load_result(self, worker_result: dict[str, object]) -> None:
        """Acknowledge a Session-requested peer avatar load."""
        task = worker_result.get("task")
        if (
            not isinstance(task, dict)
            or task.get("pipeline_name") != "peer"
            or task.get("task_name") != "avatar_load"
            or self.session_connection is None
        ):
            return
        self.session_connection.send_control(
            StreamMessage(
                message_type="avatar.loaded",
                sender_id="edge",
                session_id=str(task.get("session_id", self.config.server.experiment_id)),
                payload={
                    "avatar_load_request_id": task["avatar_load_request_id"],
                    "target_client_id": task["target_client_id"],
                    "rendering_client_id": task["rendering_client_id"],
                    "ok": bool(worker_result.get("ok", False)),
                    "error": str(worker_result.get("error", "")),
                },
            )
        )

    def _publish_peer_render_result(self, worker_result: dict[str, object]) -> None:
        """Return one completed Edge render directly to its owner client."""
        if not worker_result.get("ok", False):
            return
        task = worker_result.get("task")
        result = worker_result.get("result")
        if (
            not isinstance(task, dict)
            or task.get("pipeline_name") != "peer"
            or task.get("task_name") != "rendering"
            or not isinstance(result, dict)
        ):
            return
        rendering = result.get("rendering")
        timestamps = result.get("timestamps")
        if not isinstance(rendering, dict) or not isinstance(timestamps, dict):
            return
        owner_client_id = str(task["owner_client_id"])
        self.grpc_servers.send_offload_result(
            owner_client_id,
            StreamMessage(
                message_type="peer.rendered",
                sender_id="edge",
                session_id=str(task["session_id"]),
                payload={
                    "owner_client_id": owner_client_id,
                    "rendering_client_id": result["rendering_client_id"],
                    "rendering": rendering,
                    "timestamps": {**timestamps, "edge_peer_completed_ms": now_ms()},
                },
            ),
        )


    def record_avatar_sync(self, message: StreamMessage) -> None:
        """Persist the version and training iteration carried by avatar sync."""
        payload = message.payload
        self.resource_monitor.record_avatar_sync(
            str(payload.get("source_client_id", message.sender_id)),
            int(payload["avatar_version"]),
            int(payload["training_iteration"]),
        )

    def status(self) -> dict[str, object]:
        """Return the minimal Edge runtime state."""
        return {
            "experiment_id": self.config.server.experiment_id,
            "endpoints": self.endpoints,
            "is_running": self.is_running,
            **self.orchestrator.status(),
            "personalization_training_iterations": self._personalization_training.snapshot(),
            "resources": self.resource_monitor.edge_snapshot(),
            "output_dir": str(self.output_dir) if self.output_dir else "",
        }


def build_server(config: EdgeRuntimeConfig) -> EdgeRuntime:
    """Build an Edge runtime from its complete configuration."""
    return EdgeRuntime(config)


def _edge_preload_pipelines(runtime: dict[str, object]) -> tuple[str, ...]:
    value = runtime.get("edge_preload", [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("runtime.edge_preload must be a list of pipeline names")
    return tuple(value)


def _self_worker_task(message: StreamMessage) -> dict[str, object]:
    """Validate a self offload message and shape its first Edge worker task."""
    payload = message.payload
    if payload.get("pipeline_name") != "self":
        raise ValueError("self.offload requires pipeline_name 'self'")
    avatar_id = payload.get("avatar_id")
    entry_task_name = payload.get("entry_task_name")
    edge_task_names = payload.get("edge_task_names")
    personalization_at_edge = payload.get("personalization_at_edge", False)
    frame = payload.get("frame")
    if not isinstance(entry_task_name, str):
        raise ValueError("self.offload requires a string entry_task_name")
    if not isinstance(avatar_id, str) or not avatar_id:
        raise ValueError("self.offload requires a non-empty avatar_id")
    if not isinstance(edge_task_names, list) or not edge_task_names or not all(
        isinstance(task_name, str) for task_name in edge_task_names
    ):
        raise ValueError("self.offload requires a non-empty string edge_task_names list")
    if entry_task_name not in edge_task_names:
        raise ValueError("self.offload entry_task_name must be selected for Edge")
    if not isinstance(frame, dict):
        raise ValueError("self.offload requires an object frame")
    if not isinstance(personalization_at_edge, bool):
        raise ValueError("self.offload personalization_at_edge must be a boolean")

    worker_frame = dict(frame)
    timestamps = worker_frame.get("timestamps")
    if not isinstance(timestamps, dict):
        raise ValueError("self.offload frame requires object timestamps")
    worker_frame["timestamps"] = {**timestamps, "edge_received_ms": now_ms()}
    return {
        "pipeline_name": "self",
        "task_name": entry_task_name,
        "edge_task_names": list(edge_task_names),
        "personalization_at_edge": personalization_at_edge,
        "client_id": message.sender_id,
        "avatar_id": avatar_id,
        "session_id": message.session_id,
        "frame": worker_frame,
    }


def _personalization_worker_task(message: StreamMessage) -> dict[str, object]:
    """Validate a complete client-to-Edge personalization input."""
    payload = message.payload
    if payload.get("pipeline_name") != "personalization" or payload.get("task_name") != "update":
        raise ValueError("personalization.offload requires an update task")
    frame_idx = payload.get("frame_idx")
    image_bytes = payload.get("image_bytes")
    motion = payload.get("motion")
    if not isinstance(frame_idx, int) or not isinstance(image_bytes, bytes) or not isinstance(motion, dict):
        raise ValueError("personalization.offload requires frame_idx, image_bytes, and motion")
    return {
        "pipeline_name": "personalization",
        "task_name": "update",
        "client_id": message.sender_id,
        "frame_idx": frame_idx,
        "image_bytes": image_bytes,
        "motion": motion,
        "timestamps": dict(payload.get("timestamps", {})),
    }


def _create_output_dir(config: EdgeRuntimeConfig, runtime: dict[str, object]) -> Path | None:
    """Create one timestamped run directory and preserve its runtime config."""
    output_root = runtime.get("output_root")
    if not isinstance(output_root, str) or not output_root:
        return None
    root = Path(output_root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    output_dir = root / f"{config.server.experiment_id}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    if config.default_config_path is not None:
        shutil.copy2(config.default_config_path, output_dir / "default.yaml")
    return output_dir
