"""Edge worker handlers, isolated per participant process by the worker registry."""

from __future__ import annotations

from typing import Any

from emulation.edge.pipelines import (
    EdgePeerPipeline,
    EdgePersonalizationPipeline,
    EdgeSelfPipeline,
)


_SELF_PIPELINE: EdgeSelfPipeline | None = None
_PEER_PIPELINE: EdgePeerPipeline | None = None
_PERSONALIZATION_PIPELINE: EdgePersonalizationPipeline | None = None


def preload_self_pipeline(payload: dict[str, Any]) -> None:
    _self_pipeline(str(payload["client_id"]))


def run_self_task(task: dict[str, Any]) -> dict[str, Any]:
    return _self_pipeline().run(task)


def preload_peer_pipeline(payload: dict[str, Any]) -> None:
    _peer_pipeline(str(payload["client_id"]), str(payload.get("data_root", "")))


def run_peer_task(task: dict[str, Any]) -> dict[str, Any]:
    return _peer_pipeline().run(task)


def preload_personalization_pipeline(payload: dict[str, Any]) -> None:
    _personalization_pipeline(
        str(payload["client_id"]),
        payload.get("training_event_queue"),
    )


def run_personalization_task(task: dict[str, Any]) -> dict[str, Any]:
    pipeline = _personalization_pipeline()
    if task.get("task_name") in {"avatar_export", "state_export"}:
        return {
            "avatar_state_bytes": pipeline.export_avatar_state(
                include_personalization_state=task.get("task_name") == "state_export"
            ),
            "training_iteration": pipeline.training_iteration,
        }
    return pipeline.run(task)


def close_worker_resources() -> None:
    global _PEER_PIPELINE, _PERSONALIZATION_PIPELINE, _SELF_PIPELINE
    if _SELF_PIPELINE is not None:
        _SELF_PIPELINE.close()
        _SELF_PIPELINE = None
    if _PEER_PIPELINE is not None:
        _PEER_PIPELINE.close()
        _PEER_PIPELINE = None
    if _PERSONALIZATION_PIPELINE is not None:
        _PERSONALIZATION_PIPELINE.close()
        _PERSONALIZATION_PIPELINE = None


def _self_pipeline(owner_client_id: str | None = None) -> EdgeSelfPipeline:
    global _SELF_PIPELINE
    if _SELF_PIPELINE is None:
        if owner_client_id is None:
            raise RuntimeError("Edge self pipeline has not been preloaded")
        _SELF_PIPELINE = EdgeSelfPipeline(owner_client_id=owner_client_id)
    return _SELF_PIPELINE


def _peer_pipeline(
    owner_client_id: str | None = None,
    data_root: str | None = None,
) -> EdgePeerPipeline:
    global _PEER_PIPELINE
    if _PEER_PIPELINE is None:
        if owner_client_id is None or data_root is None:
            raise RuntimeError("Edge peer pipeline has not been preloaded")
        _PEER_PIPELINE = EdgePeerPipeline(
            owner_client_id=owner_client_id,
            data_root=data_root,
        )
    return _PEER_PIPELINE


def _personalization_pipeline(
    owner_client_id: str | None = None,
    training_event_queue: Any | None = None,
) -> EdgePersonalizationPipeline:
    global _PERSONALIZATION_PIPELINE
    if _PERSONALIZATION_PIPELINE is None:
        if owner_client_id is None:
            raise RuntimeError("Edge personalization pipeline has not been preloaded")
        _PERSONALIZATION_PIPELINE = EdgePersonalizationPipeline(
            owner_client_id,
            training_event_queue=training_event_queue,
        )
    return _PERSONALIZATION_PIPELINE
