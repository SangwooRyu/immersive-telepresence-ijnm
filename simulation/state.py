"""Small state containers shared by client and edge simulation code."""

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NodeCapacity:
    cpu_max_percent: float
    gpu_max_percent: float
    ram_mb: float
    vram_mb: float


@dataclass
class ResourceRuntimeState:
    cpu_demand_percent_ms: float = 0.0
    gpu_demand_percent_ms: float = 0.0
    ram_demand_mb_ms: float = 0.0
    vram_demand_mb_ms: float = 0.0
    current_ram_mb: float = 0.0
    current_vram_mb: float = 0.0
    cpu_ratio: float = 0.0
    gpu_ratio: float = 0.0
    ram_ratio: float = 0.0
    vram_ratio: float = 0.0
    active_tasks: set = field(default_factory=set)
    active_gpu_tasks: set = field(default_factory=set)
    active_gpu_task_count: int = 0


@dataclass
class PerformanceMetrics:
    self_fps: float = 0.0
    peer_fps: dict = field(default_factory=dict)
    peer_e2e_latency_ms: dict = field(default_factory=dict)
    peer_psnr: dict = field(default_factory=dict)


@dataclass
class PlacementState:
    self_loop: tuple = field(default_factory=lambda: ([], []))
    # Peer placement stores source client IDs, not rendering task names.
    # The first list contains every peer rendered by this client and the
    # second is the subset rendered at Edge.
    peer_loop: tuple = field(default_factory=lambda: ([], []))
    personalization: tuple = field(default_factory=lambda: ([], []))

    @classmethod
    def initial(cls, self_tasks, rendering_peer_ids, personalization_tasks):
        return cls(
            self_loop=(list(self_tasks), []),
            peer_loop=(list(rendering_peer_ids), []),
            personalization=(list(personalization_tasks), []),
        )


@dataclass
class WorkerState:
    busy_until_ms: float = 0.0
    current_frame: object = None
    pending_frames: deque = field(default_factory=deque)


@dataclass
class SelfLoopState:
    next_frame_at_ms: float = 0.0
    next_frame_id: int = 0
    generated: int = 0
    processed: int = 0
    dropped: int = 0
    pending_edge: int = 0
    landmark: WorkerState = field(default_factory=WorkerState)
    motion: WorkerState = field(default_factory=WorkerState)
    landmark_created_at_ms: float = 0.0
    motion_created_at_ms: float = 0.0


@dataclass
class PeerLoopState:
    pending_by_peer: dict = field(default_factory=dict)
    peer_order: deque = field(default_factory=deque)
    processed: dict = field(default_factory=dict)
    worker: WorkerState = field(default_factory=WorkerState)


@dataclass
class PersonalizationLoopState:
    active: bool = False
    last_update_at_ms: object = None
    reason: str = "initial"
    window_size: int = 8
    update_latency_ms: float = 0.0
    frames_seen: int = 0
    pending_inputs: deque = field(default_factory=deque)
    update_busy_until_ms: object = None
    edge_update_pending: bool = False
    migration_pending: bool = False
    updates_dropped: int = 0
    iteration: int = 0
    last_avatar_sync_iteration: int = 0
    last_avatar_sync_at_ms: object = None
    avatar_sync_events: list = field(default_factory=list)


@dataclass
class EdgeTask:
    client_id: int
    lane: str
    task_names: tuple
    source_id: object = None
    target_id: object = None
    data_type: str = "result"
    payload_mbit: float = 0.0
    input_payload_mbit: float = 0.0
    arrival_at_ms: float = 0.0
    ready_at_ms: float = 0.0
    frame_id: object = None
    created_at_ms: float = 0.0
    started_at_ms: object = None
    processing_ms: object = None


@dataclass
class EdgeWorkerState:
    pending: deque = field(default_factory=deque)
    current_task: object = None
    busy_until_ms: float = 0.0


@dataclass
class EdgeTransfer:
    target_id: int
    source_id: object
    data_type: str
    frame_id: object
    created_at_ms: float
    deliver_at_ms: float
    payload_mbit: float
    # Peer result streams stay occupied after data arrival until this release.
    stream_release_at_ms: float = 0.0
    delivery_recorded: bool = False
