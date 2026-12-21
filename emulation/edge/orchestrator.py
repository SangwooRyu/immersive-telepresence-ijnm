"""Global Edge policy orchestration and Placement decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from collections.abc import Callable
from typing import Mapping

from common.actions import KEEP_ACTION, decode_joint_action, encode_joint_action
from emulation.common.placement import (
    PLACEMENT_REQUEST_ADAPTATION,
    PLACEMENT_REQUEST_INITIALIZATION,
    PLACEMENT_REQUEST_PHASES,
    PLACEMENT_PIPELINES,
    PeerRenderingPlacement,
    Placement,
    TaskPlacement,
    validate_placement_cooldowns,
)
from emulation.edge.policies import PlacementPolicy, build_edge_policy
from emulation.edge.resource_monitor import ResourceMonitor
from emulation.edge.workers import EdgeWorkerRegistry


@dataclass
class _OrchestrationState:
    """Mutable decisions grouped behind one lock."""

    placements_by_client: dict[str, Placement] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)


class GlobalOrchestrator:
    """Own the Edge policy and turn client requests into complete Placements."""

    def __init__(
        self,
        policy_config: Mapping[str, object],
        worker_registry: EdgeWorkerRegistry,
        resource_monitor: ResourceMonitor | None = None,
        dqn_config: Mapping[str, object] | None = None,
        client_ids: tuple[str, ...] = (),
    ) -> None:
        self.policy: PlacementPolicy = build_edge_policy(
            policy_config,
            resource_monitor,
            dqn_config,
            client_ids=client_ids,
        )
        self.policy.warm_up()
        self._resource_monitor = resource_monitor
        self._worker_registry = worker_registry
        self._state = _OrchestrationState()
        self._session_placement_updater: Callable[[str, Placement], None] | None = None

    def set_session_placement_updater(
        self,
        updater: Callable[[str, Placement], None] | None,
    ) -> None:
        """Set the Session callback for prepared placement decisions."""
        self._session_placement_updater = updater

    def decide_placement(
        self,
        client_id: str,
        raw_placement: dict[str, object],
        local_intelligence: dict[str, object],
        phase: str = PLACEMENT_REQUEST_ADAPTATION,
        cooldowns: Mapping[str, bool] | None = None,
    ) -> dict[str, object]:
        """Prepare and publish Edge's next executable Placement for one client."""
        if phase not in PLACEMENT_REQUEST_PHASES:
            phases = ", ".join(sorted(PLACEMENT_REQUEST_PHASES))
            raise ValueError(f"placement request phase must be one of: {phases}")
        active_cooldowns = _cooldowns_or_unlocked(cooldowns)
        selected, decision_details = self._select_placement(
            client_id,
            raw_placement,
            local_intelligence,
            phase,
            active_cooldowns,
        )
        self._prepare_placement(client_id, selected)
        previous = self._placement_for(client_id)
        if _personalization_moves_to_local(previous, selected):
            self._worker_registry.submit_personalization_task(
                client_id,
                {
                    "pipeline_name": "personalization",
                    "task_name": "state_export",
                    "client_id": client_id,
                },
            )
        self.remember_placement(client_id, selected)
        if self._resource_monitor is not None:
            requested = Placement.from_dict(raw_placement)
            self._resource_monitor.record_placement_decision(client_id, {
                "phase": phase,
                "policy_mode": self.policy.mode,
                **decision_details,
                "cooldowns": active_cooldowns,
                "previous_placement": requested.to_dict(),
                "placement": selected.to_dict(),
                "changed": selected != requested,
            })
        return selected.to_dict()

    def _placement_for(self, client_id: str) -> Placement | None:
        with self._state.lock:
            return self._state.placements_by_client.get(client_id)

    def select_placement(
        self,
        client_id: str,
        raw_placement: dict[str, object],
        local_intelligence: dict[str, object],
        phase: str = PLACEMENT_REQUEST_ADAPTATION,
        cooldowns: Mapping[str, bool] | None = None,
    ) -> Placement:
        """Select a placement without exposing it as Edge's active decision yet."""
        selected, _ = self._select_placement(
            client_id, raw_placement, local_intelligence, phase, cooldowns,
        )
        return selected

    def _select_placement(
        self,
        client_id: str,
        raw_placement: dict[str, object],
        local_intelligence: dict[str, object],
        phase: str,
        cooldowns: Mapping[str, bool] | None,
    ) -> tuple[Placement, dict[str, object]]:
        placement = Placement.from_dict(raw_placement)
        if phase == PLACEMENT_REQUEST_INITIALIZATION and self.policy.mode not in {
            "all-local",
            "all-edge",
            "self-edge",
            "peer-edge",
            "pers-edge",
        } and not self.policy.mode.startswith("mixed-"):
            return placement, {"policy_action": None, "action": None, "policy_metadata": {}}
        decision = self.policy.decide(
            {
                "client_id": client_id,
                "placement": raw_placement,
                "local_intelligence": local_intelligence,
                "phase": phase,
                "cooldowns": cooldowns,
            }
        )
        action = _masked_joint_action(decision.action, cooldowns)
        selected = _apply_policy_decision(
            placement,
            str(decision.metadata.get("placement_mode", "")),
            action,
        )
        return _preserve_locked_placements(placement, selected, cooldowns), {
            "policy_action": int(decision.action),
            "action": int(action),
            "policy_metadata": dict(decision.metadata),
        }

    def remember_placement(self, client_id: str, placement: Placement) -> None:
        """Publish a placement after its required runtime resources are ready."""
        with self._state.lock:
            self._state.placements_by_client[client_id] = placement
        if self._session_placement_updater is not None:
            self._session_placement_updater(client_id, placement)

    def _prepare_placement(self, client_id: str, placement: Placement) -> None:
        """Wait until every currently implemented selected Edge pipeline is ready."""
        if placement.self_pipeline.edge_task_names:
            self._worker_registry.ensure_worker(client_id, "self")
        if placement.peer_rendering.edge_rendering_peer_ids:
            self._worker_registry.ensure_worker(client_id, "peer")
        if placement.personalization.edge_task_names:
            self._worker_registry.ensure_worker(client_id, "personalization")

    def status(self) -> dict[str, object]:
        """Return policy identity and Edge's latest decisions."""
        with self._state.lock:
            return {
                "policy_mode": self.policy.mode,
                "placements": {
                    client_id: placement.to_dict()
                    for client_id, placement in self._state.placements_by_client.items()
                },
            }


def _apply_policy_decision(placement: Placement, mode: str, action: int) -> Placement:
    if mode == "all-local":
        return Placement(
            self_pipeline=TaskPlacement(placement.self_pipeline.task_names),
            peer_rendering=PeerRenderingPlacement(placement.peer_rendering.rendering_peer_ids),
            personalization=TaskPlacement(placement.personalization.task_names),
        )
    if mode == "all-edge":
        return Placement(
            self_pipeline=TaskPlacement(
                placement.self_pipeline.task_names,
                placement.self_pipeline.task_names,
            ),
            peer_rendering=PeerRenderingPlacement(
                placement.peer_rendering.rendering_peer_ids,
                placement.peer_rendering.rendering_peer_ids,
            ),
            personalization=TaskPlacement(
                placement.personalization.task_names,
                placement.personalization.task_names,
            ),
        )
    if mode == "self-edge":
        return Placement(
            self_pipeline=TaskPlacement(
                placement.self_pipeline.task_names,
                placement.self_pipeline.task_names,
            ),
            peer_rendering=PeerRenderingPlacement(placement.peer_rendering.rendering_peer_ids),
            personalization=TaskPlacement(placement.personalization.task_names),
        )
    if mode == "peer-edge":
        return Placement(
            self_pipeline=TaskPlacement(placement.self_pipeline.task_names),
            peer_rendering=PeerRenderingPlacement(
                placement.peer_rendering.rendering_peer_ids,
                placement.peer_rendering.rendering_peer_ids,
            ),
            personalization=TaskPlacement(placement.personalization.task_names),
        )
    if mode == "pers-edge":
        return Placement(
            self_pipeline=TaskPlacement(placement.self_pipeline.task_names),
            peer_rendering=PeerRenderingPlacement(placement.peer_rendering.rendering_peer_ids),
            personalization=TaskPlacement(
                placement.personalization.task_names,
                placement.personalization.task_names,
            ),
        )
    return _apply_joint_action(placement, action)


def _cooldowns_or_unlocked(
    cooldowns: Mapping[str, bool] | None,
) -> dict[str, bool]:
    """Return a validated cooldown state, defaulting to every pipeline unlocked."""
    if cooldowns is None:
        return {pipeline_name: False for pipeline_name in PLACEMENT_PIPELINES}
    validate_placement_cooldowns(cooldowns)
    return {pipeline_name: cooldowns[pipeline_name] for pipeline_name in PLACEMENT_PIPELINES}


def _masked_joint_action(action: int, cooldowns: Mapping[str, bool] | None) -> int:
    """Force a locked pipeline's policy action to keep its current placement."""
    active_cooldowns = _cooldowns_or_unlocked(cooldowns)
    self_action, peer_action, personalization_action = decode_joint_action(action)
    return encode_joint_action(
        KEEP_ACTION if active_cooldowns["self"] else self_action,
        KEEP_ACTION if active_cooldowns["peer"] else peer_action,
        KEEP_ACTION if active_cooldowns["personalization"] else personalization_action,
    )


def _preserve_locked_placements(
    current: Placement,
    selected: Placement,
    cooldowns: Mapping[str, bool] | None,
) -> Placement:
    """Keep locked pipelines unchanged for policy modes without joint actions."""
    active_cooldowns = _cooldowns_or_unlocked(cooldowns)
    return Placement(
        self_pipeline=current.self_pipeline if active_cooldowns["self"] else selected.self_pipeline,
        peer_rendering=current.peer_rendering if active_cooldowns["peer"] else selected.peer_rendering,
        personalization=(
            current.personalization
            if active_cooldowns["personalization"]
            else selected.personalization
        ),
    )


def _personalization_moves_to_local(
    previous: Placement | None,
    selected: Placement,
) -> bool:
    return (
        previous is not None
        and bool(previous.personalization.edge_task_names)
        and not selected.personalization.edge_task_names
    )


def _apply_joint_action(placement: Placement, action: int) -> Placement:
    self_action, peer_action, personalization_action = decode_joint_action(action)
    return Placement(
        self_pipeline=TaskPlacement(
            placement.self_pipeline.task_names,
            _updated_edge_selection(
                placement.self_pipeline.task_names,
                placement.self_pipeline.edge_task_names,
                self_action,
                select_from_end=True,
            ),
        ),
        peer_rendering=PeerRenderingPlacement(
            placement.peer_rendering.rendering_peer_ids,
            _updated_edge_selection(
                placement.peer_rendering.rendering_peer_ids,
                placement.peer_rendering.edge_rendering_peer_ids,
                peer_action,
            ),
        ),
        personalization=TaskPlacement(
            placement.personalization.task_names,
            _updated_edge_selection(
                placement.personalization.task_names,
                placement.personalization.edge_task_names,
                personalization_action,
            ),
        ),
    )


def _updated_edge_selection(
    candidates: tuple[str, ...],
    current_selection: tuple[str, ...],
    action: int,
    select_from_end: bool = False,
) -> tuple[str, ...]:
    target_count = max(0, min(len(candidates), len(current_selection) + action - 1))
    if select_from_end:
        return candidates[-target_count:] if target_count else ()
    return candidates[:target_count]
