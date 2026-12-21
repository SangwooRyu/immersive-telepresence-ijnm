"""Motion and avatar synchronization for one telepresence session."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import queue
import time
from uuid import uuid4

from emulation.common import LatestFrameQueue, StreamMessage
from emulation.common.placement import Placement


@dataclass
class _PeerMotionRouting:
    """Current Edge rendering selections, keyed by rendering client."""

    placements: dict[str, Placement] = field(default_factory=dict)


@dataclass
class _AvatarLoadRequest:
    """One Session-to-Edge avatar load awaiting a worker acknowledgement."""

    completed: threading.Event = field(default_factory=threading.Event)
    error: str = ""


@dataclass
class _EdgeAvatarPreparation:
    """Pending avatar loads required before a peer placement becomes active."""

    requests: dict[str, _AvatarLoadRequest] = field(default_factory=dict)


class TelepresenceSessionManager:
    """Own motion routes and latest-version avatar delivery between peers."""

    def __init__(self, client_ids: set[str]) -> None:
        self._client_ids = frozenset(client_ids)
        self._lock = threading.Lock()
        self._client_outboxes: dict[str, LatestFrameQueue[StreamMessage | None]] = {}
        self._edge_outbox: LatestFrameQueue[StreamMessage | None] | None = None
        self._client_avatar_outboxes: dict[str, queue.Queue[StreamMessage | None]] = {}
        self._latest_avatars: dict[str, StreamMessage] = {}
        self._avatar_versions: dict[str, int] = {}
        self._avatar_delivered_versions: dict[str, dict[str, int]] = {}
        self._peer_motion_routing = _PeerMotionRouting()
        self._edge_avatar_preparation = _EdgeAvatarPreparation()

    def update_placement(self, client_id: str, placement: Placement) -> None:
        """Remember where this client renders each visible peer."""
        if client_id not in self._client_ids:
            raise ValueError(f"unknown placement client: {client_id!r}")
        with self._lock:
            self._peer_motion_routing.placements[client_id] = placement
            deliveries = self._missing_avatar_deliveries_locked(client_id)
        for avatar_outbox, avatar in deliveries:
            avatar_outbox.put(avatar)

    def prepare_edge_peer_avatars(
        self,
        client_id: str,
        placement: Placement,
        timeout_sec: float,
    ) -> None:
        """Load every Edge-rendered peer before activating its motion route."""
        edge_peer_ids = placement.peer_rendering.edge_rendering_peer_ids
        if not edge_peer_ids:
            return
        if timeout_sec <= 0:
            raise ValueError("edge avatar preparation timeout must be positive")
        with self._lock:
            edge_outbox = self._edge_outbox
            if edge_outbox is None:
                raise RuntimeError("no open motion stream for Edge peer avatar loading")
            requests = []
            for rendering_client_id in edge_peer_ids:
                try:
                    avatar = self._latest_avatars[rendering_client_id]
                except KeyError as error:
                    raise RuntimeError(
                        f"no avatar state available for Edge peer {rendering_client_id!r}"
                    ) from error
                request_id = uuid4().hex
                request = _AvatarLoadRequest()
                self._edge_avatar_preparation.requests[request_id] = request
                requests.append(
                    (request_id, request, _edge_peer_avatar(avatar, client_id, request_id))
                )
        try:
            deadline = time.monotonic() + timeout_sec
            for request_id, request, avatar in requests:
                edge_outbox.put_control(avatar)
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not request.completed.wait(remaining):
                    raise TimeoutError(
                        f"timed out loading Edge peer avatar for request {request_id}"
                    )
                if request.error:
                    raise RuntimeError(request.error)
        finally:
            with self._lock:
                for request_id, _, _ in requests:
                    self._edge_avatar_preparation.requests.pop(request_id, None)

    def confirm_edge_avatar_load(self, message: StreamMessage) -> None:
        """Release a placement update waiting for an Edge worker avatar load."""
        request_id = message.payload.get("avatar_load_request_id")
        if not isinstance(request_id, str):
            return
        with self._lock:
            request = self._edge_avatar_preparation.requests.get(request_id)
            if request is None:
                return
            if not message.payload.get("ok", False):
                request.error = str(message.payload.get("error", "Edge avatar load failed"))
            request.completed.set()

    def register_client_motion_stream(
        self,
        client_id: str,
        outbound: LatestFrameQueue[StreamMessage | None],
    ) -> None:
        """Register the client MotionStream that receives peer motion."""
        if client_id not in self._client_ids:
            return
        with self._lock:
            self._client_outboxes[client_id] = outbound

    def register_edge_motion_stream(self, outbound: LatestFrameQueue[StreamMessage | None]) -> None:
        """Register Edge's MotionStream for Session-to-Edge motion delivery."""
        with self._lock:
            self._edge_outbox = outbound

    def register_client_avatar_stream(
        self,
        client_id: str,
        outbound: queue.Queue[StreamMessage | None],
    ) -> None:
        """Register a client AvatarStream and replay any missing peer states."""
        if client_id not in self._client_ids:
            return
        with self._lock:
            self._client_avatar_outboxes[client_id] = outbound
            # A reconnect may have lost all previously delivered peer state.
            self._avatar_delivered_versions[client_id] = {}
            deliveries = self._missing_avatar_deliveries_locked(client_id)
        for avatar_outbox, avatar in deliveries:
            avatar_outbox.put(avatar)

    def sync_avatar(self, message: StreamMessage) -> int:
        """Store one source avatar version and send it only to stale peers."""
        client_id = message.sender_id
        if client_id == "edge":
            source_client_id = message.payload.get("source_client_id")
            if not isinstance(source_client_id, str) or not source_client_id:
                raise ValueError("Edge avatar.sync requires payload.source_client_id")
            client_id = source_client_id
            message = StreamMessage(
                message_type=message.message_type,
                sender_id=client_id,
                session_id=message.session_id,
                payload={
                    key: value
                    for key, value in message.payload.items()
                    if key != "source_client_id"
                },
                reply_to=message.reply_to,
            )
        if client_id not in self._client_ids:
            return 0
        version = message.payload.get("avatar_version")
        training_iteration = message.payload.get("training_iteration")
        if not isinstance(version, int) or isinstance(version, bool) or version < 0:
            raise ValueError("avatar.sync requires a non-negative integer avatar_version")
        if (
            not isinstance(training_iteration, int)
            or isinstance(training_iteration, bool)
            or training_iteration < 0
        ):
            raise ValueError("avatar.sync requires a non-negative integer training_iteration")

        with self._lock:
            current_version = self._avatar_versions.get(client_id, -1)
            if version < current_version:
                return 0
            self._latest_avatars[client_id] = message
            self._avatar_versions[client_id] = version
            deliveries: list[tuple[queue.Queue[StreamMessage | None], StreamMessage]] = []
            edge_deliveries: list[StreamMessage] = []
            for target_client_id, outbound in self._client_avatar_outboxes.items():
                if target_client_id == client_id:
                    continue
                if self._renders_at_edge_locked(target_client_id, client_id):
                    edge_deliveries.append(_edge_peer_avatar(message, target_client_id))
                    continue
                delivered = self._avatar_delivered_versions.setdefault(target_client_id, {})
                if delivered.get(client_id, -1) != version:
                    delivered[client_id] = version
                    deliveries.append((outbound, message))
            edge_outbox = self._edge_outbox
        if edge_deliveries and edge_outbox is None:
            raise RuntimeError("no open motion stream for Edge peer avatar delivery")
        for avatar_outbox, avatar in deliveries:
            avatar_outbox.put(avatar)
        for avatar in edge_deliveries:
            assert edge_outbox is not None
            edge_outbox.put_control(avatar)
        return len(deliveries) + len(edge_deliveries)

    def avatar_status(self) -> dict[str, object]:
        """Return the latest source and delivery versions for diagnostics."""
        with self._lock:
            return {
                "stream_clients": sorted(self._client_avatar_outboxes),
                "versions": dict(self._avatar_versions),
                "delivered_versions": {
                    client_id: dict(versions)
                    for client_id, versions in self._avatar_delivered_versions.items()
                },
            }

    def forward_client_motion_to_peers(self, message: StreamMessage) -> int:
        """Route each peer frame locally or to Edge for each rendering client."""
        if message.sender_id not in self._client_ids:
            return 0
        with self._lock:
            local_outbounds = []
            edge_targets = []
            for client_id, outbound in self._client_outboxes.items():
                if client_id == message.sender_id:
                    continue
                placement = self._peer_motion_routing.placements.get(client_id)
                if (
                    placement is not None
                    and message.sender_id
                    in placement.peer_rendering.edge_rendering_peer_ids
                ):
                    edge_targets.append(client_id)
                else:
                    local_outbounds.append(outbound)
            edge_outbound = self._edge_outbox
        if edge_targets and edge_outbound is None:
            raise RuntimeError("no open motion stream for Edge peer rendering")
        for outbound in local_outbounds:
            outbound.put_latest(message)
        for target_client_id in edge_targets:
            assert edge_outbound is not None
            edge_outbound.put_reliable(_edge_peer_motion(message, target_client_id))
        return len(local_outbounds) + len(edge_targets)

    def forward_edge_motion_to_clients(self, message: StreamMessage) -> int:
        """Route Edge motion by peer placement and return it to local personalization."""
        source_client_id = message.payload.get("source_client_id", message.sender_id)
        if not isinstance(source_client_id, str) or source_client_id not in self._client_ids:
            return 0
        source_motion = StreamMessage(
            message_type="motion.frame",
            sender_id=source_client_id,
            session_id=message.session_id,
            payload=dict(message.payload),
            reply_to=message.message_id,
        )
        with self._lock:
            source_placement = self._peer_motion_routing.placements.get(source_client_id)
            source_outbound = self._client_outboxes.get(source_client_id)
            local_outbounds = []
            edge_targets = []
            for client_id, outbound in self._client_outboxes.items():
                if client_id == source_client_id:
                    continue
                placement = self._peer_motion_routing.placements.get(client_id)
                if (
                    placement is not None
                    and source_client_id in placement.peer_rendering.edge_rendering_peer_ids
                ):
                    edge_targets.append(client_id)
                else:
                    local_outbounds.append(outbound)
            edge_outbound = self._edge_outbox
        if edge_targets and edge_outbound is None:
            raise RuntimeError("no open motion stream for Edge peer rendering")
        for outbound in local_outbounds:
            outbound.put_latest(source_motion)
        for target_client_id in edge_targets:
            assert edge_outbound is not None
            edge_outbound.put_reliable(_edge_peer_motion(source_motion, target_client_id))
        peer_count = len(local_outbounds) + len(edge_targets)
        if (
            source_placement is None
            or source_placement.personalization.edge_task_names
            or source_outbound is None
        ):
            return peer_count
        source_outbound.put_latest(
            StreamMessage(
                message_type="personalization.motion",
                sender_id="edge",
                session_id=source_motion.session_id,
                payload=dict(source_motion.payload),
                reply_to=source_motion.message_id,
            )
        )
        return peer_count + 1

    def _send_to_clients(self, message: StreamMessage, exclude_client_id: str = "") -> int:
        with self._lock:
            peers = [
                outbound
                for client_id, outbound in self._client_outboxes.items()
                if client_id != exclude_client_id
            ]
        for outbound in peers:
            outbound.put_latest(message)
        return len(peers)

    def send_motion_to_edge(self, message: StreamMessage) -> None:
        """Deliver Session-originated motion through Edge's registered stream."""
        with self._lock:
            outbound = self._edge_outbox
        if outbound is None:
            raise RuntimeError("no open motion stream for Edge")
        outbound.put_latest(message)

    def _missing_avatar_deliveries_locked(
        self,
        target_client_id: str,
    ) -> list[tuple[queue.Queue[StreamMessage | None], StreamMessage]]:
        outbound = self._client_avatar_outboxes.get(target_client_id)
        if outbound is None:
            return []
        delivered = self._avatar_delivered_versions.setdefault(target_client_id, {})
        deliveries = []
        for source_client_id, avatar in self._latest_avatars.items():
            if source_client_id == target_client_id:
                continue
            if self._renders_at_edge_locked(target_client_id, source_client_id):
                continue
            version = self._avatar_versions[source_client_id]
            if delivered.get(source_client_id, -1) != version:
                delivered[source_client_id] = version
                deliveries.append((outbound, avatar))
        return deliveries

    def _renders_at_edge_locked(self, target_client_id: str, rendering_client_id: str) -> bool:
        placement = self._peer_motion_routing.placements.get(target_client_id)
        return (
            placement is not None
            and rendering_client_id in placement.peer_rendering.edge_rendering_peer_ids
        )


def _edge_peer_motion(message: StreamMessage, target_client_id: str) -> StreamMessage:
    """Copy one source motion with the client whose Edge worker will render it."""
    return StreamMessage(
        message_type=message.message_type,
        sender_id=message.sender_id,
        session_id=message.session_id,
        payload={**message.payload, "target_client_id": target_client_id},
        reply_to=message.message_id,
    )


def _edge_peer_avatar(
    message: StreamMessage,
    target_client_id: str,
    avatar_load_request_id: str = "",
) -> StreamMessage:
    """Copy one avatar update for the Edge worker owned by a rendering client."""
    payload = {**message.payload, "target_client_id": target_client_id}
    if avatar_load_request_id:
        payload["avatar_load_request_id"] = avatar_load_request_id
    return StreamMessage(
        message_type="avatar.sync",
        sender_id=message.sender_id,
        session_id=message.session_id,
        payload=payload,
        reply_to=message.message_id,
    )
