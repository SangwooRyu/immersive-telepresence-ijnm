"""Client-owned connections to Session and Edge endpoints."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import logging
import queue
import threading
from typing import Any, Callable

import grpc

from emulation.common import LatestFrameQueue, StreamMessage, decode_message, encode_message
from emulation.common.placement import Placement, PlacementRequest
from emulation.common.rpc_names import (
    CONTROL_SERVICE,
    DATA_CONTROL_SERVICE,
    DATA_SERVICE,
    GRPC_OPTIONS,
    SESSION_SERVICE,
)


CONNECTION_TIMEOUT_SEC = 5.0


@dataclass(frozen=True)
class RuntimeTargets:
    """Endpoints owned by the Session and Edge runtimes."""

    control: str
    session: str
    data: str

    @classmethod
    def from_config(cls, edge: Mapping[str, Any], session: Mapping[str, Any]) -> "RuntimeTargets":
        edge_host = _required_host(edge, "Edge")
        session_host = _required_host(session, "Session")
        return cls(
            control=f"{session_host}:{_required_port(session, 'control_port', 'Session')}",
            session=f"{session_host}:{_required_port(session, 'session_port', 'Session')}",
            data=f"{edge_host}:{_required_port(edge, 'data_port', 'Edge')}",
        )


class ClientEdgeConnections:
    """Maintain the client's initial control, session, and data connections."""

    def __init__(
        self,
        targets: RuntimeTargets,
        client_id: str,
        avatar_id: str,
        session_id: str,
        stream_queue_maxsize: int,
        on_outbound_frame_dropped: Callable[[str], None] | None = None,
        on_inbound_bytes: Callable[[int], None] | None = None,
    ) -> None:
        self.targets = targets
        self.client_id = client_id
        self.avatar_id = avatar_id
        self.session_id = session_id
        self.stream_queue_maxsize = stream_queue_maxsize
        self._on_outbound_frame_dropped = on_outbound_frame_dropped
        self._on_inbound_bytes = on_inbound_bytes
        self._channels: dict[str, grpc.Channel] = {}
        self._streams: dict[str, _BidiConnection] = {}
        self._motion_inbox: queue.Queue[StreamMessage] = queue.Queue()
        self._motion_handler: Callable[[StreamMessage], None] | None = None
        self._motion_handler_lock = threading.Lock()
        self._avatar_inbox: queue.Queue[StreamMessage] = queue.Queue()
        self._avatar_handler: Callable[[StreamMessage], None] | None = None
        self._avatar_handler_lock = threading.Lock()
        self._offload_handler: Callable[[StreamMessage], None] | None = None
        self._offload_handler_lock = threading.Lock()
        self.is_connected = False

    def start(self, timeout: float = CONNECTION_TIMEOUT_SEC) -> None:
        """Connect to Session control/streams and Edge data endpoints."""
        if self.is_connected:
            return
        self._channels = {
            role: grpc.insecure_channel(target, options=GRPC_OPTIONS)
            for role, target in vars(self.targets).items()
        }
        try:
            for channel in self._channels.values():
                grpc.channel_ready_future(channel).result(timeout=timeout)
            self._verify_control(timeout)
            self._open_stream("motion", "session", SESSION_SERVICE, "MotionStream")
            self._open_stream("avatar", "session", SESSION_SERVICE, "AvatarStream")
            self._open_stream("offload", "data", DATA_SERVICE, "OffloadStream")
            self.is_connected = True
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        """Close streams and channels opened by :meth:`start`."""
        for stream in self._streams.values():
            stream.close()
        self._streams.clear()
        for channel in self._channels.values():
            channel.close()
        self._channels.clear()
        self.is_connected = False

    def send_motion(
        self,
        frame_idx: int,
        motion: dict[str, Any],
        timestamps: dict[str, int],
    ) -> None:
        """Send motion and frame-processing timestamps without image data."""
        if not self.is_connected:
            raise RuntimeError("Session connections have not been started")
        self._streams["motion"].send(
            StreamMessage(
                message_type="motion.frame",
                sender_id=self.client_id,
                session_id=self.session_id,
                payload={
                    "frame_idx": frame_idx,
                    "avatar_id": self.avatar_id,
                    "motion": motion,
                    "timestamps": dict(timestamps),
                },
            )
        )

    def send_offload(self, message: StreamMessage) -> None:
        """Send one pipeline input to Edge on the persistent data stream."""
        if not self.is_connected:
            raise RuntimeError("Edge connections have not been started")
        self._streams["offload"].send(message)

    def send_avatar(
        self,
        avatar_version: int,
        training_iteration: int,
        avatar_state_bytes: bytes,
    ) -> None:
        """Publish one serialized avatar snapshot to Session's AvatarStream."""
        if not self.is_connected:
            raise RuntimeError("Session connections have not been started")
        self._streams["avatar"].send(
            StreamMessage(
                message_type="avatar.sync",
                sender_id=self.client_id,
                session_id=self.session_id,
                payload={
                    "avatar_id": self.avatar_id,
                    "avatar_version": avatar_version,
                    "training_iteration": training_iteration,
                    "avatar_state_bytes": avatar_state_bytes,
                },
            )
        )

    def push_client_telemetry(self, telemetry: dict[str, object], timeout: float = 5.0) -> grpc.Future:
        """Send telemetry without blocking collection on Edge's ACK."""
        if not self.is_connected:
            raise RuntimeError("Edge connections have not been started")
        call = self._channels["data"].unary_unary(
            f"/{DATA_CONTROL_SERVICE}/PushClientTelemetry",
            request_serializer=encode_message,
            response_deserializer=lambda data: _decode_and_record_bytes(data, self._on_inbound_bytes),
        )
        future = call.future(
            StreamMessage(
                message_type="telemetry.client",
                sender_id=self.client_id,
                session_id=self.session_id,
                payload={"telemetry": dict(telemetry)},
            ),
            timeout=timeout,
        )

        def report_failure(completed: grpc.Future) -> None:
            try:
                completed.result()
            except (grpc.RpcError, grpc.FutureCancelledError) as error:
                logging.getLogger(__name__).warning("Telemetry publish failed: %s", error)

        future.add_done_callback(report_failure)
        return future

    def request_placement_decision(
        self,
        request: PlacementRequest,
        timeout: float = 20.0,
    ) -> Placement:
        """Send the current placement to Edge and return Edge's next placement."""
        if not self.is_connected:
            raise RuntimeError("Edge connections have not been started")
        call = self._channels["data"].unary_unary(
            f"/{DATA_CONTROL_SERVICE}/DecidePlacement",
            request_serializer=encode_message,
            response_deserializer=lambda data: _decode_and_record_bytes(data, self._on_inbound_bytes),
        )
        response = call(
            StreamMessage(
                message_type="placement.request",
                sender_id=self.client_id,
                session_id=self.session_id,
                payload=request.to_dict(),
            ),
            timeout=timeout,
        )
        if response.message_type != "placement.decision":
            raise RuntimeError("Edge did not return a placement decision")
        payload = response.payload.get("placement")
        if not isinstance(payload, dict):
            raise ValueError("placement decision requires an object payload.placement")
        return Placement.from_dict(payload)

    def receive_motion(self, timeout: float | None = None) -> StreamMessage:
        """Return one peer motion forwarded by Session."""
        return self._motion_inbox.get(timeout=timeout)

    def receive_avatar(self, timeout: float | None = None) -> StreamMessage:
        """Return one peer avatar forwarded by Session."""
        return self._avatar_inbox.get(timeout=timeout)

    def set_motion_handler(
        self,
        handler: Callable[[StreamMessage], None] | None,
    ) -> None:
        """Set the consumer for motion arriving on the Session stream.

        Without a handler, received motion remains available through
        :meth:`receive_motion`; this preserves the connection object's
        standalone transport behavior.
        """
        with self._motion_handler_lock:
            self._motion_handler = handler

    def set_avatar_handler(
        self,
        handler: Callable[[StreamMessage], None] | None,
    ) -> None:
        """Set the consumer for peer avatars arriving on AvatarStream.

        AvatarStream opens before the client has preloaded its peer worker.  A
        Session replay can therefore arrive before a consumer is installed;
        hand those buffered messages to the newly installed consumer as well.
        """
        with self._avatar_handler_lock:
            self._avatar_handler = handler
            if handler is None:
                return
            buffered_messages: list[StreamMessage] = []
            while True:
                try:
                    buffered_messages.append(self._avatar_inbox.get_nowait())
                except queue.Empty:
                    break
        for message in buffered_messages:
                handler(message)

    def set_offload_handler(
        self,
        handler: Callable[[StreamMessage], None] | None,
    ) -> None:
        """Set the consumer for Edge results arriving on OffloadStream."""
        with self._offload_handler_lock:
            self._offload_handler = handler

    def _verify_control(self, timeout: float) -> None:
        response = self._control_call("GetStatus", self._message("control.status"), timeout)
        if response.message_type != "control.status":
            raise RuntimeError("Session control endpoint did not acknowledge the connection")

    def get_network_assignment(
        self, timeout: float = CONNECTION_TIMEOUT_SEC
    ) -> tuple[dict[str, object] | None, float]:
        """Get Edge network settings; a None assignment means emulation is disabled."""
        if not self.is_connected:
            raise RuntimeError("Edge connections have not been started")
        response = self._control_call(
            "GetNetworkAssignment", self._message("control.network_assignment"), timeout
        )
        if response.message_type != "control.network_assignment":
            raise RuntimeError("Session did not provide a network trace assignment")
        enabled = response.payload.get("bandwidth_emulation_enabled")
        if not isinstance(enabled, bool):
            raise RuntimeError("Session returned an invalid bandwidth emulation flag")
        if not enabled:
            return None, 1.0
        assignment = response.payload.get("network_assignment")
        if not isinstance(assignment, dict):
            raise RuntimeError("Session returned an invalid network trace assignment")
        trace_scale_factor = response.payload.get("trace_scale_factor")
        if not isinstance(trace_scale_factor, (int, float)) or isinstance(trace_scale_factor, bool):
            raise RuntimeError("Session returned an invalid network trace scale factor")
        return dict(assignment), float(trace_scale_factor)

    def register_ready(self, timeout: float = CONNECTION_TIMEOUT_SEC) -> None:
        """Tell Session that local preload has completed."""
        if not self.is_connected:
            raise RuntimeError("Edge connections have not been started")
        response = self._control_call("RegisterReady", self._message("control.ready"), timeout)
        if response.message_type != "control.ready":
            raise RuntimeError("Session did not accept the ready signal")

    def wait_for_experiment_start(self, timeout: float) -> None:
        """Block until every configured client has sent its ready signal."""
        if not self.is_connected:
            raise RuntimeError("Edge connections have not been started")
        response = self._control_call(
            "WaitForStart",
            StreamMessage(
                message_type="control.wait_for_start",
                sender_id=self.client_id,
                session_id=self.session_id,
                payload={"timeout_sec": timeout},
            ),
            timeout + 1.0,
        )
        if response.message_type != "control.start" or not response.payload.get("started", False):
            raise TimeoutError("timed out waiting for every client to become ready")

    def _control_call(self, method: str, request: StreamMessage, timeout: float) -> StreamMessage:
        call = self._channels["control"].unary_unary(
            f"/{CONTROL_SERVICE}/{method}",
            request_serializer=encode_message,
            response_deserializer=lambda data: _decode_and_record_bytes(data, self._on_inbound_bytes),
        )
        return call(request, timeout=timeout)

    def _open_stream(self, name: str, role: str, service: str, method: str) -> None:
        self._streams[name] = _BidiConnection(
            channel=self._channels[role],
            method_path=f"/{service}/{method}",
            open_message=self._message(f"stream.open.{name}"),
            queue_maxsize=self.stream_queue_maxsize,
            queue_name=f"transport.{name}_outbox",
            wait_for_ack=name == "offload",
            on_frame_dropped=self._on_outbound_frame_dropped,
            on_inbound_bytes=self._on_inbound_bytes,
            on_message=(
                self._handle_received_motion
                if name == "motion"
                else self._handle_received_avatar
                if name == "avatar"
                else self._handle_received_offload if name == "offload" else None
            ),
        )
        self._streams[name].start()

    def _handle_received_motion(self, message: StreamMessage) -> None:
        with self._motion_handler_lock:
            handler = self._motion_handler
        if handler is None:
            self._motion_inbox.put(message)
            return
        handler(message)

    def _handle_received_avatar(self, message: StreamMessage) -> None:
        with self._avatar_handler_lock:
            handler = self._avatar_handler
            if handler is None:
                # Keep enqueueing under the same lock used by
                # set_avatar_handler(), so no replay can arrive between its
                # inbox drain and handler installation.
                self._avatar_inbox.put(message)
                return
        handler(message)

    def _handle_received_offload(self, message: StreamMessage) -> None:
        with self._offload_handler_lock:
            handler = self._offload_handler
        if handler is not None:
            handler(message)

    def _message(self, message_type: str) -> StreamMessage:
        return StreamMessage(
            message_type=message_type,
            sender_id=self.client_id,
            session_id=self.session_id,
        )


class _BidiConnection:
    """One persistent bidi stream."""

    def __init__(
        self,
        channel: grpc.Channel,
        method_path: str,
        open_message: StreamMessage,
        queue_maxsize: int,
        queue_name: str,
        on_frame_dropped: Callable[[str], None] | None = None,
        on_inbound_bytes: Callable[[int], None] | None = None,
        on_message=None,
        wait_for_ack: bool = False,
    ) -> None:
        self._wait_for_ack = wait_for_ack
        self._outbox: LatestFrameQueue[StreamMessage | None] = LatestFrameQueue(
            queue_maxsize, ack_key=(lambda message: message.message_id) if wait_for_ack else None,
        )
        self._closed = False
        self._queue_name = queue_name
        self._on_frame_dropped = on_frame_dropped
        self._on_inbound_bytes = on_inbound_bytes
        self._on_message = on_message
        call = channel.stream_stream(
            method_path,
            request_serializer=encode_message,
            response_deserializer=lambda data: _decode_and_record_bytes(data, self._on_inbound_bytes),
        )
        self._responses = call(self._requests())
        self._open_message = open_message
        self._receiver = threading.Thread(target=self._receive, daemon=True)

    def start(self) -> None:
        self._receiver.start()
        self._outbox.put_control(self._open_message)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._outbox.put_control(None)
        self._responses.cancel()
        self._receiver.join(timeout=1.0)

    def send(self, message: StreamMessage) -> None:
        if self._closed:
            raise RuntimeError("stream is closed")
        if message.message_type == "personalization.state_import":
            self._outbox.put_control(message)
            return
        dropped = self._outbox.put_latest(message)
        if dropped is not None and self._on_frame_dropped is not None:
            self._on_frame_dropped(self._queue_name)

    def _requests(self) -> Iterator[StreamMessage]:
        while True:
            message = self._outbox.get()
            if message is None:
                return
            yield message

    def _receive(self) -> None:
        try:
            for response in self._responses:
                if self._wait_for_ack and response.message_type == "stream.ack":
                    self._outbox.acknowledge(response.reply_to)
                    continue
                if self._on_message is not None:
                    self._on_message(response)
                if self._wait_for_ack:
                    self._outbox.put_control(StreamMessage(
                        message_type="stream.ack",
                        sender_id=self._open_message.sender_id,
                        session_id=response.session_id,
                        reply_to=response.message_id,
                    ))
        except grpc.RpcError as error:
            if not self._closed:
                return
        finally:
            self._outbox.put_control(None)


def _required_host(config: Mapping[str, Any], role: str) -> str:
    host = config.get("host")
    if not isinstance(host, str) or not host:
        raise ValueError(f"{role} requires a non-empty string 'host'")
    return host


def _decode_and_record_bytes(
    data: bytes,
    on_inbound_bytes: Callable[[int], None] | None,
) -> StreamMessage:
    """Measure an inbound encoded gRPC payload before decoding it."""
    if on_inbound_bytes is not None:
        try:
            on_inbound_bytes(len(data))
        except Exception:
            pass
    return decode_message(data)


def _required_port(config: Mapping[str, Any], name: str, role: str) -> int:
    port = config.get(name)
    if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
        raise ValueError(f"{role} requires an integer '{name}' between 1 and 65535")
    return port
