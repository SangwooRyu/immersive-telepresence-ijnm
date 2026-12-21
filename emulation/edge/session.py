"""Session lifecycle plus control and session-port gRPC servers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent import futures
from dataclasses import dataclass, field
import queue
import threading

import grpc

from emulation.common import LatestFrameQueue, StreamMessage, decode_message, encode_message
from emulation.common.placement import Placement
from emulation.common.rpc_names import CONTROL_SERVICE, GRPC_OPTIONS, SESSION_SERVICE
from emulation.common.terminal import TerminalColor
from common.config import SessionRuntimeConfig
from emulation.edge.experiment import ExperimentStartBarrier
from emulation.edge.telepresence_session import TelepresenceSessionManager


EDGE_AVATAR_PREPARATION_TIMEOUT_SEC = 20.0


@dataclass
class _NetworkEmulationState:
    bandwidth_emulation_enabled: bool = False
    assignments: dict[str, dict[str, object]] = field(default_factory=dict)
    trace_scale_factor: float = 1.0


class SessionRuntime:
    """Own experiment lifecycle, motion/avatar streams, and session state."""

    def __init__(self, config: SessionRuntimeConfig) -> None:
        self.config = config
        self.experiment_id = config.server.experiment_id
        self.start_barrier = ExperimentStartBarrier(
            {client.client_id for client in config.server.clients}
        )
        self.telepresence = TelepresenceSessionManager(
            {client.client_id for client in config.server.clients}
        )
        self.grpc_servers = SessionGrpcServers(
            config,
            handle_control=self._handle_control,
            on_message=self._record_connection,
            handle_motion=self._handle_motion,
            handle_avatar=self._handle_avatar,
        )
        self.stop_event = threading.Event()
        self._avatar_sync_sink: Callable[[StreamMessage], None] | None = None
        self._network_emulation = _NetworkEmulationState()
        self.is_running = False

    def set_avatar_sync_sink(self, sink: Callable[[StreamMessage], None] | None) -> None:
        """Set the final-report recorder for accepted avatar syncs."""
        self._avatar_sync_sink = sink

    def set_network_assignments(
        self, assignments: dict[str, dict[str, object]], trace_scale_factor: float = 1.0,
        *, bandwidth_emulation_enabled: bool = True,
    ) -> None:
        """Store Edge network settings for Client assignment requests."""
        expected_clients = {client.client_id for client in self.config.server.clients}
        unknown_clients = set(assignments) - expected_clients
        if unknown_clients:
            raise ValueError(f"network assignments contain unknown clients: {sorted(unknown_clients)}")
        self._network_emulation = _NetworkEmulationState(
            bandwidth_emulation_enabled=bandwidth_emulation_enabled,
            assignments={client_id: dict(assignment) for client_id, assignment in assignments.items()},
            trace_scale_factor=float(trace_scale_factor),
        )

    def update_placement(self, client_id: str, placement: Placement) -> None:
        """Load required Edge avatars, then activate Session peer-motion routing."""
        self.telepresence.prepare_edge_peer_avatars(
            client_id,
            placement,
            timeout_sec=EDGE_AVATAR_PREPARATION_TIMEOUT_SEC,
        )
        self.telepresence.update_placement(client_id, placement)

    @property
    def endpoints(self) -> dict[str, str]:
        """Return the control and session endpoints owned by this runtime."""
        return self.grpc_servers.endpoints

    def start(self) -> None:
        """Open control, motion, and avatar endpoints."""
        if self.is_running:
            return
        self.stop_event.clear()
        self.grpc_servers.start()
        self.is_running = True

    def stop(self) -> None:
        """Close session-owned endpoints before terminating session work."""
        self.stop_event.set()
        self.grpc_servers.stop()
        self.is_running = False

    def status(self) -> dict[str, object]:
        """Return lifecycle and participation state for this session."""
        return {
            "experiment_id": self.experiment_id,
            "endpoints": self.endpoints,
            "is_running": self.is_running,
            "experiment": self.start_barrier.status(),
            "avatars": self.telepresence.avatar_status(),
        }

    def _record_connection(self, request: StreamMessage) -> None:
        if self.start_barrier.register_connection(request.sender_id):
            _print_session(f"[Session] Client connected: {request.sender_id}")

    def _handle_control(self, method: str, request: StreamMessage) -> StreamMessage:
        if method == "GetStatus":
            return _control_response(request, "control.status", self.start_barrier.status())
        if method == "GetNetworkAssignment":
            assignment = self._network_emulation.assignments.get(request.sender_id)
            if self._network_emulation.bandwidth_emulation_enabled and assignment is None:
                raise RuntimeError(f"no network assignment for client_id: {request.sender_id!r}")
            return _control_response(
                request,
                "control.network_assignment",
                {
                    "bandwidth_emulation_enabled": self._network_emulation.bandwidth_emulation_enabled,
                    "network_assignment": dict(assignment) if assignment is not None else None,
                    "trace_scale_factor": self._network_emulation.trace_scale_factor,
                },
            )
        if method == "RegisterReady":
            ready, expected, started_now = self.start_barrier.register_ready(request.sender_id)
            _print_session(f"[Session] Client ready: {request.sender_id} ({ready}/{expected})")
            if started_now:
                _print_experiment_started("[Session] All clients are ready; experiment started.")
            return _control_response(
                request,
                "control.ready",
                {"ready_clients": ready, "expected_clients": expected, "started": started_now},
            )
        if method == "WaitForStart":
            timeout = request.payload.get("timeout_sec", self.config.server.start_timeout_sec)
            if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
                raise ValueError("WaitForStart requires a positive timeout_sec")
            started = self.start_barrier.wait_for_start(float(timeout))
            return _control_response(
                request,
                "control.start",
                {"started": started},
            )
        raise ValueError(f"unsupported Session control method: {method}")

    def _handle_motion(self, request: StreamMessage, outbound: LatestFrameQueue[StreamMessage | None]) -> None:
        if request.sender_id == "edge":
            self.telepresence.register_edge_motion_stream(outbound)
            if request.message_type == "motion.frame":
                self.telepresence.forward_edge_motion_to_clients(request)
            elif request.message_type == "avatar.loaded":
                self.telepresence.confirm_edge_avatar_load(request)
        else:
            self.telepresence.register_client_motion_stream(request.sender_id, outbound)
            if request.message_type == "motion.frame":
                self.telepresence.forward_client_motion_to_peers(request)
        self._record_connection(request)

    def _handle_avatar(
        self,
        request: StreamMessage,
        outbound: queue.Queue[StreamMessage | None],
    ) -> None:
        """Delegate all avatar versioning and delivery to Telepresence."""
        if request.message_type == "stream.open.avatar":
            self.telepresence.register_client_avatar_stream(request.sender_id, outbound)
        elif request.message_type == "stream.open.edge_avatar":
            pass
        elif request.message_type == "avatar.sync":
            self.telepresence.sync_avatar(request)
            if self._avatar_sync_sink is not None:
                self._avatar_sync_sink(request)
        self._record_connection(request)


def build_session(config: SessionRuntimeConfig) -> SessionRuntime:
    """Build one session runtime for an experiment."""
    return SessionRuntime(config)


class SessionGrpcServers:
    """Servers on ports owned by SessionRuntime: control and session streams."""

    def __init__(
        self,
        config: SessionRuntimeConfig,
        handle_control: Callable[[str, StreamMessage], StreamMessage],
        on_message: Callable[[StreamMessage], None],
        handle_motion: Callable[[StreamMessage, LatestFrameQueue[StreamMessage | None]], None],
        handle_avatar: Callable[[StreamMessage, queue.Queue[StreamMessage | None]], None],
    ) -> None:
        self.host = config.host
        self._configured_ports = {
            "control": config.control_port,
            "session": config.session_port,
        }
        self._handle_control = handle_control
        self._on_message = on_message
        self._max_workers = max(8, 2 * len(config.server.clients) + 2)
        self._stream_queue_maxsize = int(config.defaults["queues"]["maxsize"])
        self._handle_motion = handle_motion
        self._handle_avatar = handle_avatar
        self._servers: dict[str, grpc.Server] = {}
        self._bound_ports: dict[str, int] = {}

    @property
    def endpoints(self) -> dict[str, str]:
        return {
            role: f"{self.host}:{self._bound_ports.get(role, port)}"
            for role, port in self._configured_ports.items()
        }

    def start(self) -> None:
        if self._servers:
            return
        definitions = {
            "control": (CONTROL_SERVICE, self._control_handlers()),
            "session": (SESSION_SERVICE, self._session_handlers()),
        }
        try:
            for role, (service, handlers) in definitions.items():
                server = grpc.server(
                    futures.ThreadPoolExecutor(max_workers=self._max_workers),
                    options=GRPC_OPTIONS,
                )
                server.add_generic_rpc_handlers((
                    grpc.method_handlers_generic_handler(service, handlers),
                ))
                bound_port = server.add_insecure_port(f"{self.host}:{self._configured_ports[role]}")
                if bound_port == 0:
                    raise RuntimeError(f"could not bind session {role} gRPC server")
                server.start()
                self._servers[role] = server
                self._bound_ports[role] = bound_port
        except Exception:
            self.stop()
            raise

    def stop(self, grace: float = 0.0) -> None:
        servers = tuple(self._servers.values())
        self._servers.clear()
        self._bound_ports.clear()
        for server in servers:
            server.stop(grace)
        for server in servers:
            server.wait_for_termination()

    def _control_handlers(self) -> dict[str, grpc.RpcMethodHandler]:
        return {
            method: grpc.unary_unary_rpc_method_handler(
                self._make_control_handler(method),
                request_deserializer=decode_message,
                response_serializer=encode_message,
            )
            for method in (
                "InitializeSession",
                "EndSession",
                "GetStatus",
                "GetNetworkAssignment",
                "RegisterReady",
                "WaitForStart",
            )
        }

    def _session_handlers(self) -> dict[str, grpc.RpcMethodHandler]:
        return {
            "MotionStream": grpc.stream_stream_rpc_method_handler(
                self._motion_stream,
                request_deserializer=decode_message,
                response_serializer=encode_message,
            ),
            "AvatarStream": grpc.stream_stream_rpc_method_handler(
                self._avatar_stream,
                request_deserializer=decode_message,
                response_serializer=encode_message,
            ),
        }

    def _make_control_handler(
        self,
        method: str,
    ) -> Callable[[StreamMessage, grpc.ServicerContext], StreamMessage]:
        def handler(request: StreamMessage, context: grpc.ServicerContext) -> StreamMessage:
            del context
            self._on_message(request)
            return self._handle_control(method, request)

        return handler

    def _avatar_stream(
        self,
        requests: Iterable[StreamMessage],
        context: grpc.ServicerContext,
    ) -> Iterator[StreamMessage]:
        outbound: queue.Queue[StreamMessage | None] = queue.Queue()
        closed = threading.Event()

        def receive_requests() -> None:
            try:
                for request in requests:
                    self._handle_avatar(request, outbound)
            except grpc.RpcError:
                pass
            finally:
                closed.set()
                outbound.put(None)

        threading.Thread(target=receive_requests, daemon=True).start()
        while context.is_active():
            try:
                response = outbound.get(timeout=0.1)
            except queue.Empty:
                if closed.is_set():
                    return
                continue
            if response is None:
                return
            yield response

    def _motion_stream(
        self,
        requests: Iterable[StreamMessage],
        context: grpc.ServicerContext,
    ) -> Iterator[StreamMessage]:
        outbound: LatestFrameQueue[StreamMessage | None] = LatestFrameQueue(
            self._stream_queue_maxsize,
        )
        closed = threading.Event()

        def receive_requests() -> None:
            try:
                for request in requests:
                    self._handle_motion(request, outbound)
            except grpc.RpcError:
                # Client-side stream cancellation is a normal shutdown path.
                pass
            finally:
                closed.set()
                outbound.put_control(None)

        threading.Thread(target=receive_requests, daemon=True).start()
        while context.is_active():
            try:
                response = outbound.get(timeout=0.1)
            except queue.Empty:
                if closed.is_set():
                    return
                continue
            if response is None:
                return
            yield response


def _control_response(
    request: StreamMessage,
    message_type: str,
    payload: dict[str, object],
) -> StreamMessage:
    return StreamMessage(
        message_type=message_type,
        sender_id="session",
        session_id=request.session_id,
        reply_to=request.message_id,
        payload=payload,
    )


def _print_session(message: str) -> None:
    print(f"{TerminalColor.YELLOW}{message}{TerminalColor.RESET}", flush=True)




def _print_experiment_started(message: str) -> None:
    print(f"{TerminalColor.BRIGHT_GREEN}{message}{TerminalColor.RESET}", flush=True)
