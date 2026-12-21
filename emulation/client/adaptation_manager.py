"""Execution placement state for the client pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from threading import Event, Lock, RLock, Thread
from typing import Any, Callable

from emulation.common.placement import (
    PLACEMENT_REQUEST_ADAPTATION,
    PLACEMENT_PIPELINES,
    PeerRenderingPlacement,
    Placement,
    PlacementRequest,
    TaskPlacement,
)


@dataclass(frozen=True)
class ExecutionContext:
    """Placement decision for one pipeline frame."""

    pipeline_name: str
    frame_idx: int
    placement: Placement


@dataclass
class _PeriodicRequestControl:
    """Lifecycle state for the optional periodic placement requester."""

    interval_sec: float
    stop_event: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    thread: Thread | None = None


@dataclass
class _PlacementCooldowns:
    """Per-pipeline cooldown timers for placements applied by this client."""

    duration_sec: float
    locked_until_by_pipeline: dict[str, float] = field(
        default_factory=lambda: {
            pipeline_name: 0.0
            for pipeline_name in PLACEMENT_PIPELINES
        }
    )

    def snapshot(self) -> dict[str, bool]:
        now = time.monotonic()
        return {
            pipeline_name: now < self.locked_until_by_pipeline[pipeline_name]
            for pipeline_name in PLACEMENT_PIPELINES
        }

    def start_for_changes(self, previous: Placement, current: Placement) -> None:
        if self.duration_sec <= 0.0:
            return
        locked_until = time.monotonic() + self.duration_sec
        for pipeline_name in _changed_pipelines(previous, current):
            self.locked_until_by_pipeline[pipeline_name] = locked_until


class AdaptationManager:
    """Store the current placement decision for each client pipeline."""

    def __init__(
        self,
        pipelines: dict[str, Any],
        rendering_peer_ids: tuple[str, ...] = (),
        on_placement_applied: Callable[[Placement, Placement], None] | None = None,
        periodic_request: bool = False,
        request_interval_sec: float = 0.0,
        placement_cooldown_sec: float = 0.0,
    ) -> None:
        self._lock = RLock()
        self._placement = _initial_placement(pipelines, rendering_peer_ids)
        self._placement_decider: Callable[[PlacementRequest], Placement] | None = None
        self._on_placement_applied = on_placement_applied
        self._periodic_request = _periodic_request_control(
            periodic_request,
            request_interval_sec,
        )
        self._cooldowns = _placement_cooldowns(placement_cooldown_sec)

    @property
    def placement(self) -> Placement:
        """Return the currently applied placement."""
        with self._lock:
            return self._placement

    def update_placement(self, placement: Placement) -> Placement:
        """Apply the complete Placement selected by Edge."""
        with self._lock:
            _validate_candidate_units(self._placement, placement)
            previous_placement = self._placement
            self._placement = placement
            self._cooldowns.start_for_changes(previous_placement, placement)
            on_placement_applied = self._on_placement_applied
        if on_placement_applied is not None:
            on_placement_applied(previous_placement, placement)
        return placement

    def set_placement_decider(
        self,
        placement_decider: Callable[[PlacementRequest], Placement],
    ) -> None:
        """Connect the manager to the transport that asks Edge for a decision."""
        with self._lock:
            self._placement_decider = placement_decider

    def request_placement_decision(
        self,
        phase: str = PLACEMENT_REQUEST_ADAPTATION,
    ) -> Placement:
        """Build a local placement request, then apply Edge's response."""
        with self._lock:
            placement_decider = self._placement_decider
            request = PlacementRequest(
                placement=self._placement,
                local_intelligence=self._build_local_intelligence(),
                phase=phase,
                cooldowns=self._cooldowns.snapshot(),
            )
        if placement_decider is None:
            raise RuntimeError("placement decider has not been configured")
        return self.update_placement(placement_decider(request))

    def start_periodic_placement_requests(self) -> None:
        """Begin requesting updated placements at the configured interval."""
        control = self._periodic_request
        if control is None:
            return
        with control.lock:
            if control.thread is not None and control.thread.is_alive():
                return
            control.stop_event.clear()
            control.thread = Thread(
                target=self._run_periodic_placement_requests,
                name="placement-request-control",
                daemon=True,
            )
            control.thread.start()

    def stop_periodic_placement_requests(self) -> None:
        """Stop the periodic placement requester, if it is running."""
        control = self._periodic_request
        if control is None:
            return
        control.stop_event.set()
        with control.lock:
            thread = control.thread
        if thread is not None:
            thread.join(timeout=1.0)
        with control.lock:
            if control.thread is thread and (thread is None or not thread.is_alive()):
                control.thread = None

    def _run_periodic_placement_requests(self) -> None:
        control = self._periodic_request
        if control is None:
            return
        while not control.stop_event.wait(control.interval_sec):
            try:
                self.request_placement_decision()
            except Exception as error:
                if not control.stop_event.is_set():
                    print(f"[AdaptationManager] Periodic placement request failed: {error}", flush=True)

    def _build_local_intelligence(self) -> dict[str, object]:
        """Return local decision inputs; populated as local analysis is added."""
        return {}

    def current_context(self, pipeline_name: str, frame_idx: int) -> ExecutionContext:
        """Return a pipeline's current placement for a specific input frame."""
        with self._lock:
            _pipeline_placement(self._placement, pipeline_name)
            return ExecutionContext(
                pipeline_name=pipeline_name,
                frame_idx=frame_idx,
                placement=self._placement,
            )


def _initial_placement(
    pipelines: dict[str, Any],
    rendering_peer_ids: tuple[str, ...],
) -> Placement:
    """Create the all-local placement declared by the runtime pipeline config."""
    self_tasks = _pipeline_tasks(pipelines, "self")
    _pipeline_tasks(pipelines, "peer")
    personalization_tasks = _pipeline_tasks(pipelines, "personalization")
    return Placement(
        self_pipeline=TaskPlacement(self_tasks),
        peer_rendering=PeerRenderingPlacement(tuple(rendering_peer_ids)),
        personalization=TaskPlacement(personalization_tasks),
    )


def _periodic_request_control(
    enabled: bool,
    interval_sec: float,
) -> _PeriodicRequestControl | None:
    """Create periodic request state only when the feature is enabled."""
    if not enabled:
        return None
    if interval_sec <= 0.0:
        raise ValueError("placement.request.interval_sec must be greater than zero")
    return _PeriodicRequestControl(interval_sec=interval_sec)


def _placement_cooldowns(cooldown_sec: float) -> _PlacementCooldowns:
    """Create validated client-side cooldown state."""
    if cooldown_sec < 0.0:
        raise ValueError("placement.cooldown_sec must not be negative")
    return _PlacementCooldowns(duration_sec=cooldown_sec)


def _changed_pipelines(previous: Placement, current: Placement) -> tuple[str, ...]:
    """Return the independent pipelines whose executable placement changed."""
    changed = []
    if previous.self_pipeline != current.self_pipeline:
        changed.append("self")
    if previous.peer_rendering != current.peer_rendering:
        changed.append("peer")
    if previous.personalization != current.personalization:
        changed.append("personalization")
    return tuple(changed)


def _pipeline_placement(placement: Placement, pipeline_name: str) -> TaskPlacement | PeerRenderingPlacement:
    placements = {
        "self": placement.self_pipeline,
        "peer": placement.peer_rendering,
        "personalization": placement.personalization,
    }
    try:
        return placements[pipeline_name]
    except KeyError as error:
        raise ValueError(f"unknown pipeline: {pipeline_name!r}") from error


def _pipeline_tasks(pipelines: dict[str, Any], pipeline_name: str) -> tuple[str, ...]:
    try:
        config = pipelines[pipeline_name]
    except KeyError as error:
        raise ValueError(f"pipeline configuration is missing {pipeline_name!r}") from error
    if not isinstance(config, dict):
        raise ValueError(f"pipeline {pipeline_name!r} must be a configuration object")
    tasks = config.get("tasks")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(task, str) for task in tasks):
        raise ValueError(f"pipeline {pipeline_name!r} requires a non-empty 'tasks' list")
    if len(tasks) != len(set(tasks)):
        raise ValueError(f"pipeline {pipeline_name!r} has duplicate tasks")
    return tuple(tasks)


def _validate_candidate_units(current: Placement, updated: Placement) -> None:
    if current.self_pipeline.task_names != updated.self_pipeline.task_names:
        raise ValueError("Edge cannot change configured self tasks")
    if current.personalization.task_names != updated.personalization.task_names:
        raise ValueError("Edge cannot change configured personalization tasks")
    if current.peer_rendering.rendering_peer_ids != updated.peer_rendering.rendering_peer_ids:
        raise ValueError("Edge cannot change the configured rendering peers")
