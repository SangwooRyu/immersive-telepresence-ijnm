"""Data-port gRPC server owned by the Edge runtime."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent import futures
import queue
import threading

import grpc

from emulation.common import LatestFrameQueue, StreamMessage, decode_message, encode_message
from emulation.common.placement import PLACEMENT_REQUEST_PHASES, validate_placement_cooldowns
from emulation.common.rpc_names import DATA_CONTROL_SERVICE, DATA_SERVICE, GRPC_OPTIONS
from common.config import EdgeRuntimeConfig


class EdgeGrpcServers:
    """Open and close Edge's offload/data endpoint only."""

    def __init__(
        self,
        config: EdgeRuntimeConfig,
        on_client_telemetry,
        on_inbound_bytes,
        on_placement_request,
        on_offload_message,
    ) -> None:
        self.host = config.host
        self._configured_port = config.data_port
        self.stream_queue_maxsize = int(config.defaults["queues"]["maxsize"])
        # Each persistent OffloadStream occupies one gRPC worker. Leave room
        # for every client's placement and telemetry RPCs at the same time.
        self._max_workers = max(8, 3 * len(config.server.clients) + 2)
        self._server: grpc.Server | None = None
        self._bound_port: int | None = None
        self._on_client_telemetry = on_client_telemetry
        self._on_inbound_bytes = on_inbound_bytes
        self._on_placement_request = on_placement_request
        self._on_offload_message = on_offload_message
        self._offload_outboxes: dict[str, LatestFrameQueue[StreamMessage | None]] = {}
        self._offload_lock = threading.Lock()

    @property
    def endpoints(self) -> dict[str, str]:
        port = self._bound_port if self._bound_port is not None else self._configured_port
        return {"data": f"{self.host}:{port}"}

    def start(self) -> None:
        """Start the data gRPC server."""
        if self._server is not None:
            return
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=self._max_workers), options=GRPC_OPTIONS)
        handlers = {
            "OffloadStream": grpc.stream_stream_rpc_method_handler(
                self._consume_stream,
                request_deserializer=self._decode_and_record_uplink,
                response_serializer=encode_message,
            ),
        }
        control_handlers = {
            "PushClientTelemetry": grpc.unary_unary_rpc_method_handler(
                self._push_client_telemetry,
                request_deserializer=self._decode_and_record_uplink,
                response_serializer=encode_message,
            ),
            "DecidePlacement": grpc.unary_unary_rpc_method_handler(
                self._decide_placement,
                request_deserializer=self._decode_and_record_uplink,
                response_serializer=encode_message,
            ),
        }
        server.add_generic_rpc_handlers(
            (
                grpc.method_handlers_generic_handler(DATA_SERVICE, handlers),
                grpc.method_handlers_generic_handler(DATA_CONTROL_SERVICE, control_handlers),
            )
        )
        bound_port = server.add_insecure_port(f"{self.host}:{self._configured_port}")
        if bound_port == 0:
            raise RuntimeError("could not bind edge data gRPC server")
        server.start()
        self._server = server
        self._bound_port = bound_port

    def stop(self, grace: float = 0.0) -> None:
        """Stop the data endpoint and wait for its resources to release."""
        if self._server is None:
            return
        self._server.stop(grace).wait()
        self._server = None
        self._bound_port = None
        with self._offload_lock:
            self._offload_outboxes.clear()

    def send_offload_result(self, owner_client_id: str, message: StreamMessage) -> None:
        """Send one Edge result through the owner's persistent OffloadStream."""
        with self._offload_lock:
            try:
                outbound = self._offload_outboxes[owner_client_id]
            except KeyError as error:
                raise RuntimeError(
                    f"no open OffloadStream for owner client {owner_client_id!r}"
                ) from error
        if message.message_type == "personalization.state_import":
            outbound.put_control(message)
        else:
            outbound.put_latest(message)

    def _consume_stream(
        self,
        requests: Iterable[StreamMessage],
        context: grpc.ServicerContext,
    ) -> Iterator[StreamMessage]:
        outbound: LatestFrameQueue[StreamMessage | None] = LatestFrameQueue(
            self.stream_queue_maxsize, ack_key=lambda message: message.message_id,
        )
        closed = threading.Event()
        client_id = ""

        def receive_requests() -> None:
            nonlocal client_id
            try:
                for request in requests:
                    if request.message_type == "stream.ack":
                        outbound.acknowledge(request.reply_to)
                        continue
                    client_id = request.sender_id
                    self._register_offload_outbox(client_id, outbound)
                    self._on_offload_message(request)
                    if request.message_type != "stream.open.offload":
                        outbound.put_control(StreamMessage(
                            message_type="stream.ack", sender_id="edge",
                            session_id=request.session_id, reply_to=request.message_id,
                        ))
            except grpc.RpcError:
                pass
            finally:
                self._unregister_offload_outbox(client_id, outbound)
                closed.set()
                outbound.put_control(None)

        threading.Thread(target=receive_requests, daemon=True).start()
        while context is None or context.is_active():
            try:
                response = outbound.get(timeout=0.1)
            except queue.Empty:
                if closed.is_set():
                    return
                continue
            if response is None:
                return
            yield response

    def _register_offload_outbox(
        self,
        client_id: str,
        outbound: LatestFrameQueue[StreamMessage | None],
    ) -> None:
        with self._offload_lock:
            self._offload_outboxes[client_id] = outbound

    def _unregister_offload_outbox(
        self,
        client_id: str,
        outbound: LatestFrameQueue[StreamMessage | None],
    ) -> None:
        if not client_id:
            return
        with self._offload_lock:
            if self._offload_outboxes.get(client_id) is outbound:
                del self._offload_outboxes[client_id]

    def _push_client_telemetry(
        self,
        request: StreamMessage,
        context: grpc.ServicerContext,
    ) -> StreamMessage:
        del context
        if request.message_type != "telemetry.client":
            raise ValueError("PushClientTelemetry requires telemetry.client")
        telemetry = request.payload.get("telemetry")
        if not isinstance(telemetry, dict):
            raise ValueError("client telemetry requires an object payload.telemetry")
        status = self._on_client_telemetry(
            request.sender_id,
            telemetry,
            request.session_id,
        )
        return StreamMessage(
            message_type="telemetry.ack",
            sender_id="edge",
            session_id=request.session_id,
            reply_to=request.message_id,
            payload=status,
        )

    def _decide_placement(
        self,
        request: StreamMessage,
        context: grpc.ServicerContext,
    ) -> StreamMessage:
        del context
        if request.message_type != "placement.request":
            raise ValueError("DecidePlacement requires placement.request")
        raw_placement = request.payload.get("placement")
        if not isinstance(raw_placement, dict):
            raise ValueError("placement request requires an object payload.placement")
        local_intelligence = request.payload.get("local_intelligence", {})
        if not isinstance(local_intelligence, dict):
            raise ValueError("placement request requires an object payload.local_intelligence")
        phase = request.payload.get("phase")
        if phase not in PLACEMENT_REQUEST_PHASES:
            phases = ", ".join(sorted(PLACEMENT_REQUEST_PHASES))
            raise ValueError(f"placement request requires phase to be one of: {phases}")
        cooldowns = request.payload.get("cooldowns")
        if not isinstance(cooldowns, dict):
            raise ValueError("placement request requires an object payload.cooldowns")
        validate_placement_cooldowns(cooldowns)
        placement = self._on_placement_request(
            request.sender_id,
            raw_placement,
            local_intelligence,
            phase,
            cooldowns,
        )
        return StreamMessage(
            message_type="placement.decision",
            sender_id="edge",
            session_id=request.session_id,
            reply_to=request.message_id,
            payload={"placement": placement},
        )

    def _decode_and_record_uplink(self, data: bytes) -> StreamMessage:
        """Measure data-port application payload bytes before handling a request."""
        request = decode_message(data)
        self._on_inbound_bytes(request.sender_id, len(data))
        return request
