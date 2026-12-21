"""Shared placement state for the Client, Edge, and Session runtimes.

The Client owns its current placement state, while Edge policies decide its
updates and the Session uses peer-rendering selections for routing. Self and
personalization pipelines place named tasks; the peer pipeline instead places
rendering work per source peer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping


PLACEMENT_REQUEST_INITIALIZATION = "initialization"
PLACEMENT_REQUEST_ADAPTATION = "adaptation"
PLACEMENT_REQUEST_PHASES = frozenset(
    (PLACEMENT_REQUEST_INITIALIZATION, PLACEMENT_REQUEST_ADAPTATION)
)
PLACEMENT_PIPELINES = ("self", "peer", "personalization")


@dataclass(frozen=True)
class TaskPlacement:
    """Placement of the named tasks in one non-peer pipeline."""

    task_names: tuple[str, ...]
    edge_task_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_selection("task", self.task_names, self.edge_task_names)

    @property
    def local_task_names(self) -> tuple[str, ...]:
        """Return tasks not selected for Edge execution."""
        edge_tasks = set(self.edge_task_names)
        return tuple(task_name for task_name in self.task_names if task_name not in edge_tasks)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "task_names": list(self.task_names),
            "edge_task_names": list(self.edge_task_names),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TaskPlacement:
        return cls(
            task_names=_string_tuple(raw, "task_names"),
            edge_task_names=_string_tuple(raw, "edge_task_names"),
        )


@dataclass(frozen=True)
class PeerRenderingPlacement:
    """Placement of rendering work for every peer visible to one client."""

    rendering_peer_ids: tuple[str, ...]
    edge_rendering_peer_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_selection(
            "rendering peer",
            self.rendering_peer_ids,
            self.edge_rendering_peer_ids,
        )

    @property
    def local_rendering_peer_ids(self) -> tuple[str, ...]:
        """Return peers whose rendering remains on this client."""
        edge_peers = set(self.edge_rendering_peer_ids)
        return tuple(peer_id for peer_id in self.rendering_peer_ids if peer_id not in edge_peers)

    def with_rendering_peers(
        self,
        rendering_peer_ids: tuple[str, ...],
    ) -> PeerRenderingPlacement:
        """Synchronize session peers, keeping valid Edge selections intact.

        Newly visible peers are local by default; departed peers are removed
        from the Edge selection.
        """
        peer_ids = tuple(rendering_peer_ids)
        edge_peers = tuple(
            peer_id for peer_id in self.edge_rendering_peer_ids if peer_id in peer_ids
        )
        return replace(
            self,
            rendering_peer_ids=peer_ids,
            edge_rendering_peer_ids=edge_peers,
        )

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "rendering_peer_ids": list(self.rendering_peer_ids),
            "edge_rendering_peer_ids": list(self.edge_rendering_peer_ids),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> PeerRenderingPlacement:
        return cls(
            rendering_peer_ids=_string_tuple(raw, "rendering_peer_ids"),
            edge_rendering_peer_ids=_string_tuple(raw, "edge_rendering_peer_ids"),
        )


@dataclass(frozen=True)
class Placement:
    """The complete placement state for one client runtime."""

    self_pipeline: TaskPlacement
    peer_rendering: PeerRenderingPlacement
    personalization: TaskPlacement

    def to_dict(self) -> dict[str, dict[str, list[str]]]:
        """Return the JSON-compatible shape used by the data-control RPC."""
        return {
            "self_pipeline": self.self_pipeline.to_dict(),
            "peer_rendering": self.peer_rendering.to_dict(),
            "personalization": self.personalization.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> Placement:
        return cls(
            self_pipeline=TaskPlacement.from_dict(_object(raw, "self_pipeline")),
            peer_rendering=PeerRenderingPlacement.from_dict(_object(raw, "peer_rendering")),
            personalization=TaskPlacement.from_dict(_object(raw, "personalization")),
        )


@dataclass(frozen=True)
class PlacementRequest:
    """Client state and locally derived inputs used for one Edge decision."""

    placement: Placement
    local_intelligence: dict[str, object] = field(default_factory=dict)
    phase: str = PLACEMENT_REQUEST_ADAPTATION
    cooldowns: dict[str, bool] = field(default_factory=lambda: _default_cooldowns())

    def __post_init__(self) -> None:
        if self.phase not in PLACEMENT_REQUEST_PHASES:
            phases = ", ".join(sorted(PLACEMENT_REQUEST_PHASES))
            raise ValueError(f"placement request phase must be one of: {phases}")
        validate_placement_cooldowns(self.cooldowns)

    def to_dict(self) -> dict[str, object]:
        return {
            "placement": self.placement.to_dict(),
            "local_intelligence": dict(self.local_intelligence),
            "phase": self.phase,
            "cooldowns": dict(self.cooldowns),
        }


def validate_placement_cooldowns(cooldowns: Mapping[str, object]) -> None:
    """Validate the per-pipeline lock state included with a placement request."""
    if set(cooldowns) != set(PLACEMENT_PIPELINES):
        names = ", ".join(PLACEMENT_PIPELINES)
        raise ValueError(f"placement request cooldowns must contain exactly: {names}")
    if not all(isinstance(cooldowns[name], bool) for name in PLACEMENT_PIPELINES):
        raise ValueError("placement request cooldowns must contain boolean values")


def _default_cooldowns() -> dict[str, bool]:
    return {pipeline_name: False for pipeline_name in PLACEMENT_PIPELINES}


def _validate_selection(
    unit_name: str,
    candidates: tuple[str, ...],
    edge_selection: tuple[str, ...],
) -> None:
    if len(candidates) != len(set(candidates)):
        raise ValueError(f"{unit_name} candidates must not contain duplicates")
    if len(edge_selection) != len(set(edge_selection)):
        raise ValueError(f"selected Edge {unit_name}s must not contain duplicates")
    unknown = set(edge_selection) - set(candidates)
    if unknown:
        raise ValueError(f"selected Edge {unit_name}s are not candidates: {sorted(unknown)}")


def _object(raw: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"placement requires object {key!r}")
    return value


def _string_tuple(raw: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"placement requires string list {key!r}")
    return tuple(value)
