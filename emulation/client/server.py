"""Client runtime construction and lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import queue
import shutil
import threading
import time
from uuid import uuid4

from emulation.client.adaptation_manager import AdaptationManager, ExecutionContext
from emulation.client.grpc_client import ClientEdgeConnections, RuntimeTargets
from emulation.common import StreamMessage
from emulation.common.placement import PLACEMENT_REQUEST_INITIALIZATION, Placement
from common.config import ClientRuntimeConfig
from emulation.client.resource_monitor import ResourceMonitor
from emulation.client.pipelines import (
    PeerPipeline,
    PeerPipelineServices,
    SelfPipeline,
    SelfPipelineConfig,
    SelfPipelineServices,
)
from emulation.client.timing import now_ms
from emulation.client.workers import QueueWorker, create_queue, start_queue_worker
from emulation.common.terminal import TerminalColor


SHUTDOWN_DRAIN_TIMEOUT_SEC = 5.0


@dataclass
class RuntimeState:
    """Mutable worker and lifecycle state owned by one client runtime."""

    workers: dict[str, QueueWorker] = field(default_factory=dict)
    stop_event: threading.Event = field(default_factory=threading.Event)
    result_relay_stop_event: threading.Event = field(default_factory=threading.Event)
    result_queue: object | None = None
    result_thread: threading.Thread | None = None
    last_worker_queue_metrics: dict[str, dict[str, int]] = field(default_factory=dict)
    is_running: bool = False
    is_experiment_started: bool = False


@dataclass
class AvatarSyncState:
    """Request correlation, versioning, and export scheduling state."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    pending_results: dict[str, queue.Queue[dict[str, object]]] = field(default_factory=dict)
    pending_results_lock: threading.Lock = field(default_factory=threading.Lock)
    version: int = 0
    last_synced_training_iteration: int = -1
    last_export_request_time: float = 0.0


@dataclass
class InitialPeerAvatarState:
    """Initial peer-avatar load barrier state."""

    expected_client_ids: set[str]
    loaded_client_ids: set[str] = field(default_factory=set)
    ready: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        if not self.expected_client_ids:
            self.ready.set()


class ClientRuntime:
    """Client runtime with the complete, already-loaded configuration."""

    def __init__(self, config: ClientRuntimeConfig) -> None:
        self.config = config
        placement_config = config.defaults["placement"]
        placement_request = placement_config["request"]
        self.adaptation_manager = AdaptationManager(
            config.defaults["pipelines"],
            rendering_peer_ids=tuple(
                client.client_id
                for client in config.server.clients
                if client.client_id != config.client.client_id
            ),
            on_placement_applied=self._handle_placement_applied,
            periodic_request=bool(placement_request["periodic"]),
            request_interval_sec=float(placement_request["interval_sec"]),
            placement_cooldown_sec=float(placement_config["cooldown_sec"]),
        )
        self.resource_monitor = ResourceMonitor(
            log_interval_sec=float(config.defaults["runtime"]["resource_log_interval_sec"]),
            telemetry_interval_sec=float(
                config.defaults["telemetry"]["client_telemetry_interval_sec"]
            ),
        )
        self.debug_output_dir = None
        if config.defaults["runtime"].get("debug", False):
            self.debug_output_dir = (
                Path(config.defaults["runtime"]["debug_output_root"])
                / config.server.experiment_id
                / config.client.client_id
            )
        self.edge_connections = ClientEdgeConnections(
            targets=RuntimeTargets.from_config(config.server.edge, config.server.session),
            client_id=config.client.client_id,
            avatar_id=config.client.avatar_id,
            session_id=config.server.experiment_id,
            stream_queue_maxsize=int(config.defaults["queues"]["maxsize"]),
            on_outbound_frame_dropped=self.resource_monitor.record_queue_drop,
            on_inbound_bytes=self.resource_monitor.record_downlink_bytes,
        )
        self.resource_monitor.set_telemetry_sink(self._push_client_telemetry)
        self._runtime = RuntimeState()
        self._avatar_sync = AvatarSyncState()
        self._initial_peer_avatars = InitialPeerAvatarState(
            expected_client_ids={
                client.client_id for client in config.server.clients
                if client.client_id != config.client.client_id
            }
        )
        self.self_pipeline = SelfPipeline(
            config=SelfPipelineConfig(
                sequence_root=Path(config.client.data_root) / config.client.avatar_id,
                fps=float(config.defaults["runtime"]["self_stream_fps"]),
                session_duration_sec=float(config.defaults["runtime"]["session_duration_sec"]),
                use_timing_breakdown=bool(
                    config.defaults["runtime"].get("use_breakdown", False)
                ),
            ),
            services=SelfPipelineServices(
                adaptation_manager=self.adaptation_manager,
                submit_task=self._submit_local_task,
                submit_offloaded_task=self._submit_offloaded_task,
                publish_motion=self._publish_motion,
                submit_personalization=self._submit_personalization_task,
                record_source_frame=self.resource_monitor.record_source_frame,
                record_frame_completed=self.resource_monitor.record_pipeline_frame_completed,
                record_frame_dropped=self.resource_monitor.record_pipeline_frame_dropped,
            ),
        )
        self.peer_pipeline = PeerPipeline(
            queue_maxsize=int(config.defaults["queues"]["maxsize"]),
            services=PeerPipelineServices(
                submit_task=self._submit_peer_task,
                record_frame_received=self.resource_monitor.record_peer_frame_received,
                record_frame_dropped=self.resource_monitor.record_pipeline_frame_dropped,
            ),
        )

    def start(self) -> None:
        """Prepare the client runtime."""
        if self._runtime.is_running:
            return
        if self.debug_output_dir is not None:
            shutil.rmtree(self.debug_output_dir, ignore_errors=True)
            self.debug_output_dir.mkdir(parents=True)
        self._runtime.stop_event.clear()
        self._runtime.result_relay_stop_event.clear()
        self._runtime.is_experiment_started = False
        try:
            self.edge_connections.start()
            self.adaptation_manager.set_placement_decider(
                self.edge_connections.request_placement_decision
            )
        except Exception:
            self.edge_connections.stop()
            raise
        self._runtime.is_running = True

    def preload_pipelines(self) -> None:
        """Create and preload every worker pipeline before initial avatar sync.

        Model loading will be added to this explicit preload step later.
        """
        if not self._runtime.is_running:
            raise RuntimeError("client runtime has not been started")
        if self._runtime.workers:
            return

        queue_maxsize = int(self.config.defaults["queues"]["maxsize"])
        result_queue_maxsize = int(self.config.defaults["queues"]["result_maxsize"])
        workers: dict[str, QueueWorker] = {}
        result_queue = create_queue(result_queue_maxsize)
        try:
            workers["self_landmark"] = start_queue_worker(
                "client-self-landmark-worker",
                queue_maxsize,
                result_queue,
                "emulation.client.tasks:run_landmark_task",
                preload_handler_path="emulation.client.tasks:preload_landmark_stage",
            )
            workers["self_motion"] = start_queue_worker(
                "client-self-motion-worker",
                queue_maxsize,
                result_queue,
                "emulation.client.tasks:run_motion_task",
                preload_handler_path="emulation.client.tasks:preload_motion_stage",
            )
            workers["peer"] = start_queue_worker(
                "client-peer-worker",
                0,
                result_queue,
                "emulation.client.tasks:run_peer_task",
                preload_handler_path="emulation.client.tasks:preload_rendering_stage",
                preload_payload={"data_root": self.config.client.data_root},
            )
            workers["personalization"] = start_queue_worker(
                "client-personalization-worker",
                queue_maxsize,
                result_queue,
                "emulation.client.tasks:run_personalization_task",
                preload_handler_path="emulation.client.tasks:preload_personalization_stage",
                preload_payload={"client_id": self.config.client.client_id},
                reliable_controls=True,
            )
        except Exception:
            for worker in workers.values():
                worker.stop()
            result_queue.close()
            result_queue.join_thread()
            raise
        self._runtime.workers = workers
        self._runtime.result_queue = result_queue
        self._runtime.result_thread = threading.Thread(
            target=self._run_result_relay,
            name=f"{self.config.client.client_id}-self-result-relay",
            daemon=True,
        )
        self._runtime.result_thread.start()
        self.edge_connections.set_motion_handler(self._handle_session_motion)
        self.edge_connections.set_avatar_handler(self._submit_peer_avatar)
        self.edge_connections.set_offload_handler(self._handle_edge_offload)

    def run_self_pipeline(self) -> int:
        """Run the input portion of the self pipeline."""
        if not self._runtime.is_running:
            raise RuntimeError("client runtime has not been started")
        if not self._runtime.workers:
            raise RuntimeError("pipelines have not been preloaded")
        if not self._runtime.is_experiment_started:
            raise RuntimeError("experiment has not been started by Session")
        return self.self_pipeline.run(self._runtime.stop_event)

    def get_network_assignment(self) -> tuple[dict[str, object] | None, float]:
        """Get Edge network settings before contributing to the barrier."""
        return self.edge_connections.get_network_assignment()

    def register_ready(self) -> None:
        """Register local preload completion with the Session start barrier."""
        if not self._runtime.workers:
            raise RuntimeError("pipelines must be preloaded before registering ready")
        self.adaptation_manager.request_placement_decision(PLACEMENT_REQUEST_INITIALIZATION)
        self.edge_connections.register_ready()

    def wait_for_experiment_start(self) -> None:
        """Wait until Session confirms that every configured client is ready."""
        self.edge_connections.wait_for_experiment_start(self.config.server.start_timeout_sec)
        self.resource_monitor.start()
        self._runtime.is_experiment_started = True
        self.adaptation_manager.start_periodic_placement_requests()

    def _submit_local_task(
        self,
        context,
        task_name: str,
        frame: dict[str, object],
    ) -> None:
        """Route a local pipeline task to its dedicated worker queue."""
        if task_name not in context.placement.self_pipeline.local_task_names:
            raise ValueError(f"task {task_name!r} is not local for {context.pipeline_name!r}")

        worker_name = f"{context.pipeline_name}_{task_name}"
        try:
            worker = self._runtime.workers[worker_name]
        except KeyError as error:
            raise ValueError(f"no worker configured for task {worker_name!r}") from error

        dropped_task = worker.submit(
            {
                "pipeline_name": context.pipeline_name,
                "task_name": task_name,
                "frame_idx": context.frame_idx,
                "execution_context": context,
                "frame": dict(frame),
                "use_breakdown": bool(
                    self.config.defaults["runtime"].get("use_breakdown", False)
                ),
            }
        )
        if dropped_task is not None:
            self.self_pipeline.discard_task(dropped_task)

    def _submit_personalization_task(
        self,
        context: ExecutionContext,
        frame: dict[str, object],
    ) -> None:
        """Route a completed self frame to its selected personalization owner."""
        if self._runtime.stop_event.is_set():
            return
        payload = frame["payload"]
        if not isinstance(payload, dict):
            raise ValueError("personalization frame requires an object payload")
        if context.placement.personalization.edge_task_names:
            self.edge_connections.send_offload(
                StreamMessage(
                    message_type="personalization.offload",
                    sender_id=self.config.client.client_id,
                    session_id=self.config.server.experiment_id,
                    payload={
                        "pipeline_name": "personalization",
                        "task_name": "update",
                        "frame_idx": frame["frame_idx"],
                        "image_bytes": payload["image_bytes"],
                        "motion": payload["motion"],
                        "timestamps": dict(frame["timestamps"]),
                    },
                )
            )
            return

        worker = self._runtime.workers["personalization"]
        worker.submit(
            {
                "client_id": self.config.client.client_id,
                "pipeline_name": "personalization",
                "task_name": "update",
                "frame_idx": frame["frame_idx"],
                "image_bytes": payload["image_bytes"],
                "motion": payload["motion"],
            }
        )

    def _handle_placement_applied(
        self,
        previous_placement: Placement,
        placement: Placement,
    ) -> None:
        """Move local training state after personalization begins routing to Edge."""
        worker = self._runtime.workers.get("personalization")
        if worker is None:
            return
        if previous_placement.personalization.edge_task_names:
            if not placement.personalization.edge_task_names:
                self._request_personalization_task(
                    worker,
                    "deactivate",
                    timeout_sec=60.0,
                    allow_replacement=True,
                )
            return
        if not placement.personalization.edge_task_names:
            return
        self._request_personalization_task(
            worker,
            "deactivate",
            timeout_sec=60.0,
            allow_replacement=True,
        )
        exported = self._personalization_result_payload(
            self._request_personalization_task(
                worker,
                "avatar_export",
                timeout_sec=60.0,
                task_payload={"include_personalization_state": True},
                allow_replacement=True,
            ),
            "state export",
        )
        avatar_state_bytes = exported.get("avatar_state_bytes")
        if not isinstance(avatar_state_bytes, bytes):
            raise RuntimeError("personalization state export returned no avatar-state bytes")
        self.edge_connections.send_offload(
            StreamMessage(
                message_type="personalization.state_import",
                sender_id=self.config.client.client_id,
                session_id=self.config.server.experiment_id,
                payload={
                    "avatar_state_bytes": avatar_state_bytes,
                    "avatar_version": self._avatar_sync.version,
                },
            )
        )

    def _run_result_relay(self) -> None:
        """Route completed landmark tasks to the next stage without waiting for FPS."""
        if self._runtime.result_queue is None:
            return
        poll_interval_sec = float(self.config.defaults["queues"]["result_poll_interval_sec"])
        while not self._runtime.result_relay_stop_event.is_set():
            try:
                result = self._runtime.result_queue.get(timeout=poll_interval_sec)
            except queue.Empty:
                continue
            if not isinstance(result, dict):
                continue
            self.self_pipeline.handle_task_result(result)
            self.peer_pipeline.handle_task_result(result)
            self._handle_peer_render_result(result)
            self._handle_peer_avatar_result(result)
            self._handle_personalization_result(result)

    def _handle_peer_render_result(self, worker_result: dict[str, object]) -> None:
        task = worker_result.get("task")
        if not isinstance(task, dict) or task.get("pipeline_name") != "peer" or task.get("task_name") != "rendering":
            return
        if not worker_result.get("ok", False):
            return
        result = worker_result.get("result")
        if not isinstance(result, dict):
            return
        rendering = result.get("rendering")
        if not isinstance(rendering, dict):
            return
        render_bytes = rendering.get("render_bytes")
        if not isinstance(render_bytes, bytes):
            return

        peer_id = str(rendering.get("client_id", "unknown-peer"))
        timestamps = result.get("timestamps")
        created_ms = timestamps.get("created_ms") if isinstance(timestamps, dict) else None
        e2e_ms = now_ms() - int(created_ms) if isinstance(created_ms, int) else None
        psnr = rendering.get("qc_psnr")
        self.resource_monitor.record_peer_render(
            peer_id=peer_id,
            e2e_ms=e2e_ms,
            psnr=float(psnr) if isinstance(psnr, (int, float)) else None,
        )
        if self.debug_output_dir is None:
            return

        avatar_id = str(rendering.get("avatar_id", "unknown-avatar"))
        client_id = str(rendering.get("client_id", "unknown-client"))
        frame_idx = int(rendering.get("frame_idx", -1))
        output_dir = self.debug_output_dir / "peer_stage" / avatar_id
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{client_id}_{frame_idx:06d}.jpg").write_bytes(render_bytes)

    def queue_metrics(self) -> dict[str, dict[str, int]]:
        """Return cumulative worker queue and result-relay metrics."""
        worker_metrics = {
            name: worker.metrics() for name, worker in self._runtime.workers.items()
        }
        if not worker_metrics:
            worker_metrics = dict(self._runtime.last_worker_queue_metrics)
        return worker_metrics

    def _submit_offloaded_task(
        self,
        context: ExecutionContext,
        task_name: str,
        frame: dict[str, object],
    ) -> None:
        """Send the minimum self-frame input required by the selected Edge tasks."""
        if context.pipeline_name != "self":
            raise ValueError(f"unsupported offloaded pipeline: {context.pipeline_name!r}")
        self.edge_connections.send_offload(
            _self_offload_message(
                client_id=self.config.client.client_id,
                avatar_id=self.config.client.avatar_id,
                session_id=self.config.server.experiment_id,
                context=context,
                task_name=task_name,
                frame=frame,
            )
        )

    def _publish_motion(
        self,
        frame_idx: int,
        motion: dict[str, object],
        timestamps: dict[str, int],
    ) -> None:
        """Publish local motion output to Session after the motion worker finishes."""
        if self._runtime.stop_event.is_set():
            return
        self.edge_connections.send_motion(frame_idx, motion, timestamps)

    def _push_client_telemetry(self, telemetry: dict[str, object]) -> None:
        """Publish one completed monitor window through Edge's data control RPC."""
        self.edge_connections.push_client_telemetry(telemetry)

    def _submit_peer_motion(self, message: StreamMessage) -> None:
        """Store Session-forwarded motion in the per-client peer scheduler."""
        self.peer_pipeline.submit_motion(message)

    def _handle_session_motion(self, message: StreamMessage) -> None:
        """Route Session motion either to peer rendering or local personalization."""
        if message.message_type == "motion.frame":
            self._submit_peer_motion(message)
            return
        if message.message_type != "personalization.motion":
            return
        payload = message.payload
        frame_idx = payload.get("frame_idx")
        motion = payload.get("motion")
        if not isinstance(frame_idx, int) or not isinstance(motion, dict):
            raise ValueError("personalization motion requires frame_idx and motion")
        image_bytes = self.self_pipeline.read_source_image(frame_idx)
        self._runtime.workers["personalization"].submit(
            {
                "client_id": self.config.client.client_id,
                "pipeline_name": "personalization",
                "task_name": "update",
                "frame_idx": frame_idx,
                "image_bytes": image_bytes,
                "motion": motion,
            }
        )

    def _handle_edge_offload(self, message: StreamMessage) -> None:
        """Apply Edge offload results to their local pipeline."""
        if message.message_type == "personalization.state_import":
            avatar_version = message.payload.get("avatar_version")
            training_iteration = message.payload.get("training_iteration")
            with self._avatar_sync.lock:
                self._avatar_sync.version = max(self._avatar_sync.version, avatar_version)
                self._avatar_sync.last_synced_training_iteration = max(
                    self._avatar_sync.last_synced_training_iteration,
                    training_iteration,
                )
            self._runtime.workers["personalization"].submit(
                {
                    "pipeline_name": "personalization",
                    "task_name": "state_import",
                    "client_id": self.config.client.client_id,
                    "avatar_state_bytes": message.payload.get("avatar_state_bytes"),
                }
            )
            return
        if message.message_type != "peer.rendered":
            return
        self._handle_peer_render_result(
            {
                "ok": True,
                "task": {"pipeline_name": "peer", "task_name": "rendering"},
                "result": dict(message.payload),
            }
        )

    def _submit_peer_avatar(self, message: StreamMessage) -> None:
        """Load a Session-forwarded peer avatar before declaring this client ready."""
        if message.message_type != "avatar.sync":
            return
        client_id = message.sender_id
        if client_id == self.config.client.client_id:
            return
        avatar_state_bytes = message.payload.get("avatar_state_bytes")
        avatar_version = message.payload.get("avatar_version")
        if not isinstance(avatar_state_bytes, bytes):
            raise ValueError("peer avatar sync requires avatar_state_bytes")
        if not isinstance(avatar_version, int) or isinstance(avatar_version, bool):
            raise ValueError("peer avatar sync requires an integer avatar_version")
        worker = self._runtime.workers.get("peer")
        if worker is None:
            raise RuntimeError("peer worker has not been preloaded")
        dropped_task = worker.submit(
            {
                "pipeline_name": "peer",
                "task_name": "avatar_load",
                "source_client_id": client_id,
                "avatar_version": avatar_version,
                "avatar_state_bytes": avatar_state_bytes,
                "use_breakdown": bool(
                    self.config.defaults["runtime"].get("use_breakdown", False)
                ),
            }
        )
        if dropped_task is not None:
            raise RuntimeError("peer avatar load replaced a queued task")

    def _submit_peer_task(self, task: dict[str, object]) -> None:
        """Submit the scheduler's next peer-render task to its single worker."""
        worker = self._runtime.workers.get("peer")
        if worker is None:
            raise RuntimeError("peer worker has not been preloaded")
        dropped_task = worker.submit({
            **task,
            "use_breakdown": bool(
                self.config.defaults["runtime"].get("use_breakdown", False)
            ),
        })
        if dropped_task is not None:
            raise RuntimeError("peer scheduler submitted while a peer task was already queued")

    def export_avatar_to_session(
        self,
        timeout_sec: float = 60.0,
        force: bool = False,
    ) -> int | None:
        """Sync a new personalization training iteration through AvatarStream.

        ``force`` is reserved for initial sync, matching the old runtime's
            behavior when no training iteration has run yet.
        """
        if timeout_sec <= 0:
            raise ValueError("avatar export timeout must be greater than zero")
        if not self._runtime.is_running:
            raise RuntimeError("client runtime has not been started")
        worker = self._runtime.workers.get("personalization")
        if worker is None:
            raise RuntimeError("personalization worker has not been preloaded")

        with self._avatar_sync.lock:
            status = self._request_personalization_task(worker, "avatar_status", timeout_sec)
            status_payload = self._personalization_result_payload(status, "status")
            training_iteration = int(status_payload.get("training_iteration", 0))
            if (
                not force
                and training_iteration <= self._avatar_sync.last_synced_training_iteration
            ):
                return None

            self._avatar_sync.version += 1
            exported_result = self._request_personalization_task(worker, "avatar_export", timeout_sec)
            exported = self._personalization_result_payload(exported_result, "export")
            if not isinstance(exported, dict):
                raise RuntimeError("personalization avatar export returned no result")
            avatar_state_bytes = exported.get("avatar_state_bytes")
            if not isinstance(avatar_state_bytes, bytes):
                raise RuntimeError("personalization avatar export returned no avatar-state bytes")
            self.edge_connections.send_avatar(
                self._avatar_sync.version,
                int(exported.get("training_iteration", training_iteration)),
                avatar_state_bytes,
            )
            self._avatar_sync.last_synced_training_iteration = int(
                exported.get("training_iteration", training_iteration)
            )
            self._avatar_sync.last_export_request_time = time.monotonic()
            return self._avatar_sync.version

    def _schedule_avatar_export(self, training_iteration: int) -> None:
        """Request a worker-side export after the configured sync interval."""
        if training_iteration <= self._avatar_sync.last_synced_training_iteration:
            return
        interval_sec = float(self.config.defaults["runtime"]["avatar_sync_interval_sec"])
        if interval_sec <= 0:
            raise ValueError("runtime.avatar_sync_interval_sec must be greater than zero")
        now = time.monotonic()
        if now - self._avatar_sync.last_export_request_time < interval_sec:
            return

        worker = self._runtime.workers.get("personalization")
        if worker is None:
            return
        self._avatar_sync.last_export_request_time = now
        worker.submit(
            {
                "client_id": self.config.client.client_id,
                "pipeline_name": "personalization",
                "task_name": "avatar_export",
                "periodic_sync": True,
            }
        )

    def _send_periodic_avatar_export(self, exported: dict[str, object]) -> None:
        """Send a completed personalization-worker export through Session."""
        avatar_state_bytes = exported.get("avatar_state_bytes")
        if not isinstance(avatar_state_bytes, bytes):
            print(
                f"{TerminalColor.YELLOW}[Client] Periodic avatar export returned no state"
                f"{TerminalColor.RESET}",
                flush=True,
            )
            return
        training_iteration = int(exported.get("training_iteration", 0))
        with self._avatar_sync.lock:
            if training_iteration <= self._avatar_sync.last_synced_training_iteration:
                return
            self._avatar_sync.version += 1
            self.edge_connections.send_avatar(
                self._avatar_sync.version,
                training_iteration,
                avatar_state_bytes,
            )
            self._avatar_sync.last_synced_training_iteration = training_iteration

    def _request_personalization_task(
        self,
        worker: QueueWorker,
        task_name: str,
        timeout_sec: float,
        task_payload: dict[str, object] | None = None,
        allow_replacement: bool = False,
    ) -> dict[str, object]:
        request_id = uuid4().hex
        response_queue: queue.Queue[dict[str, object]] = queue.Queue(maxsize=1)
        with self._avatar_sync.pending_results_lock:
            self._avatar_sync.pending_results[request_id] = response_queue
        try:
            dropped_task = worker.submit(
                {
                    "pipeline_name": "personalization",
                    "task_name": task_name,
                    "request_id": request_id,
                    "client_id": self.config.client.client_id,
                    "use_breakdown": bool(
                        self.config.defaults["runtime"].get("use_breakdown", False)
                    ),
                    **(task_payload or {}),
                }
            )
            if dropped_task is not None and not allow_replacement:
                raise RuntimeError(f"personalization {task_name} replaced a queued task")
            try:
                return response_queue.get(timeout=timeout_sec)
            except queue.Empty as error:
                raise TimeoutError(f"timed out waiting for personalization {task_name}") from error
        finally:
            with self._avatar_sync.pending_results_lock:
                self._avatar_sync.pending_results.pop(request_id, None)

    @staticmethod
    def _personalization_result_payload(
        worker_result: dict[str, object],
        task_name: str,
    ) -> dict[str, object]:
        if not worker_result.get("ok", False):
            raise RuntimeError(
                f"personalization avatar {task_name} failed: {worker_result.get('error', '')}"
            )
        payload = worker_result.get("result")
        if not isinstance(payload, dict):
            raise RuntimeError(f"personalization avatar {task_name} returned no result")
        return payload

    def wait_for_initial_peer_avatars(self, timeout_sec: float = 60.0) -> None:
        """Wait until every configured peer avatar has loaded in the peer worker."""
        if timeout_sec <= 0:
            raise ValueError("peer avatar timeout must be greater than zero")
        if not self._initial_peer_avatars.ready.wait(timeout_sec):
            missing = (
                self._initial_peer_avatars.expected_client_ids
                - self._initial_peer_avatars.loaded_client_ids
            )
            raise TimeoutError(f"timed out waiting for peer avatars: {sorted(missing)}")

    def _handle_personalization_result(self, result: dict[str, object]) -> None:
        task = result.get("task")
        if not isinstance(task, dict) or task.get("pipeline_name") != "personalization":
            return
        if task.get("periodic_sync"):
            if not result.get("ok", False):
                print(
                    f"{TerminalColor.YELLOW}[Client] Periodic avatar export failed: "
                    f"{result.get('error', '')}{TerminalColor.RESET}",
                    flush=True,
                )
                return
            exported = result.get("result")
            if isinstance(exported, dict):
                self._send_periodic_avatar_export(exported)
            return
        request_id = task.get("request_id")
        if isinstance(request_id, str):
            with self._avatar_sync.pending_results_lock:
                response_queue = self._avatar_sync.pending_results.get(request_id)
            if response_queue is not None:
                response_queue.put_nowait(result)
            return
        if task.get("task_name") != "update" or not result.get("ok", False):
            return
        update = result.get("result")
        if isinstance(update, dict):
            self._schedule_avatar_export(int(update.get("training_iteration", 0)))

    def _handle_peer_avatar_result(self, result: dict[str, object]) -> None:
        task = result.get("task")
        if not isinstance(task, dict) or task.get("task_name") != "avatar_load":
            return
        if not result.get("ok", False):
            return
        client_id = str(task.get("source_client_id", ""))
        if client_id not in self._initial_peer_avatars.expected_client_ids:
            return
        self._initial_peer_avatars.loaded_client_ids.add(client_id)
        avatar_version = task.get("avatar_version")
        print(
            f"{TerminalColor.CYAN}[Client] Peer avatar synced: "
            f"client_id={client_id}, version={avatar_version}{TerminalColor.RESET}",
            flush=True,
        )
        if self._initial_peer_avatars.expected_client_ids.issubset(
            self._initial_peer_avatars.loaded_client_ids
        ):
            self._initial_peer_avatars.ready.set()

    def stop(self) -> None:
        """Stop input first, then drain worker results before process teardown."""
        self._runtime.stop_event.set()
        self.adaptation_manager.stop_periodic_placement_requests()
        self.edge_connections.set_motion_handler(None)
        self.edge_connections.set_offload_handler(None)
        self.edge_connections.set_avatar_handler(None)
        self.edge_connections.stop()

        self._drain_pipelines(SHUTDOWN_DRAIN_TIMEOUT_SEC)
        self._runtime.last_worker_queue_metrics = {
            name: worker.metrics() for name, worker in self._runtime.workers.items()
        }
        for worker in self._runtime.workers.values():
            worker.stop()
        self._runtime.workers = {}
        self._runtime.result_relay_stop_event.set()
        if self._runtime.result_thread is not None:
            self._runtime.result_thread.join(timeout=1.0)
            self._runtime.result_thread = None
        if self._runtime.result_queue is not None:
            self._runtime.result_queue.close()
            self._runtime.result_queue.join_thread()
            self._runtime.result_queue = None
        self.resource_monitor.stop()
        self._runtime.is_running = False
        self._runtime.is_experiment_started = False

    def _drain_pipelines(self, timeout_sec: float) -> None:
        """Let the result relay reach terminal pipeline states before shutdown."""
        if self._runtime.result_thread is None:
            return
        deadline = time.monotonic() + timeout_sec
        self.self_pipeline.wait_until_idle(max(deadline - time.monotonic(), 0.0))
        self.peer_pipeline.wait_until_idle(max(deadline - time.monotonic(), 0.0))


def build_server(config: ClientRuntimeConfig) -> ClientRuntime:
    """Build the client runtime from its complete configuration."""
    return ClientRuntime(config)


def _self_offload_message(
    client_id: str,
    avatar_id: str,
    session_id: str,
    context: ExecutionContext,
    task_name: str,
    frame: dict[str, object],
) -> StreamMessage:
    """Build the Edge input without exposing local-only frame metadata."""
    edge_tasks = context.placement.self_pipeline.edge_task_names
    if task_name not in edge_tasks:
        raise ValueError(f"task {task_name!r} is not selected for Edge execution")

    frame_idx = frame.get("frame_idx")
    payload = frame.get("payload")
    if not isinstance(frame_idx, int) or not isinstance(payload, dict):
        raise ValueError("offloaded self frame requires an integer frame_idx and object payload")
    image_bytes = payload.get("image_bytes")
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("offloaded self frame requires non-empty image_bytes")

    timestamps = dict(frame.get("timestamps", {}))
    # This is the terminal timestamp for work assigned to the Client.  For an
    # offloaded frame, the next timestamp is recorded by Edge on receipt.
    timestamps["local_completed_ms"] = now_ms()
    edge_frame: dict[str, object] = {
        "frame_idx": frame_idx,
        "payload": {"image_bytes": image_bytes},
        "timestamps": timestamps,
    }
    if task_name == "motion":
        kpt_original = payload.get("kpt_original")
        if not isinstance(kpt_original, list):
            raise ValueError("offloaded motion requires landmark kpt_original")
        edge_frame["payload"]["kpt_original"] = kpt_original

    return StreamMessage(
        message_type="self.offload",
        sender_id=client_id,
        session_id=session_id,
        payload={
            "pipeline_name": "self",
            "avatar_id": avatar_id,
            "entry_task_name": task_name,
            "edge_task_names": list(edge_tasks),
            "personalization_at_edge": bool(
                context.placement.personalization.edge_task_names
            ),
            "frame": edge_frame,
        },
    )
