"""Emulation-only adapter from live telemetry to the shared DQN contract.

The simulator owns training.  This module only reads the Edge resource monitor
and the current placement request, creates the observation shape defined by
``common.dqn``, and runs a model trained by simulation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from common.actions import ACTION_MASK_KEY, valid_action_mask
from common.dqn import DqnModel, ObservationSpec
from emulation.edge.resource_monitor import ResourceMonitor


class ResourceMonitorObservationBuilder:
    """Build one canonical DQN observation from Edge runtime telemetry."""

    def __init__(
        self,
        resource_monitor: ResourceMonitor,
        spec: ObservationSpec,
        dqn_config: Mapping[str, object],
    ) -> None:
        self.resource_monitor = resource_monitor
        self.spec = spec
        self._drl = dict(dqn_config)
        self._refs = _mapping(dqn_config.get("ref_value", {}))

    def build(
        self,
        client_id: str,
        placement: Mapping[str, object],
        local_intelligence: Mapping[str, object] | None = None,
        cooldowns: Mapping[str, bool] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return the exact observation dictionary expected by simulation DQN."""
        client_id = str(client_id)
        client_history = self.resource_monitor.client_history(client_id)
        edge_history = self.resource_monitor.edge_history()
        latest_clients = self.resource_monitor.latest_client_samples()
        network_history = _history(
            client_history, self.spec.window_size, 2,
            lambda sample: _network_vector(_mapping(sample).get("network", {}), 0.0, self._refs),
        )
        network_history[:, 0] = _history(
            self.resource_monitor.uplink_history(), self.spec.window_size, 1,
            lambda sample: [_norm_mbps(
                _mapping(sample.get("uplink_mbps_by_client", {})).get(client_id, 0.0), self._refs
            )],
        )[:, 0]
        observation = {
            "edge_status_history": _history(
                edge_history,
                self.spec.window_size,
                4,
                _resource_vector,
            ),
            "target_client_resource_history": _history(
                client_history,
                self.spec.window_size,
                4,
                lambda sample: _resource_vector(_mapping(sample).get("resources", {})),
            ),
            "target_client_network_history": network_history,
            "target_client_qoe_history": _history(
                client_history,
                self.spec.window_size,
                3,
                lambda sample: _qoe_vector(_mapping(sample), self._refs),
            ),
            "target_client_provided_qoe_history": _provided_qoe_history(
                client_id,
                [self.resource_monitor.client_history(receiver_id)
                 for receiver_id in latest_clients if receiver_id != client_id],
                self.spec.window_size,
                self._refs,
            ),
            "client_count": np.asarray(
                [_ratio(len(latest_clients), self._refs["client_count"])], dtype=np.float32
            ),
            "request_state": _request_state(
                placement,
                client_history,
                self._refs,
            ),
        }
        if self.spec.use_action_mask:
            observation[ACTION_MASK_KEY] = _placement_mask(placement, cooldowns)
        return observation


class EmulationDqn:
    """Lazy inference-only loader for a simulation-trained DQN artifact."""

    def __init__(
        self,
        resource_monitor: ResourceMonitor,
        model_path: str,
        dqn_config: Mapping[str, object],
        deterministic: bool = True,
    ) -> None:
        self.dqn_config = dict(dqn_config)
        self.spec = ObservationSpec.from_dqn_config(self.dqn_config)
        self.observations = ResourceMonitorObservationBuilder(
            resource_monitor, self.spec, self.dqn_config
        )
        self.model_path = model_path
        self.deterministic = deterministic
        self._model: DqnModel | None = None

    def load(self) -> "EmulationDqn":
        """Load the persisted model without requiring a placement request."""
        if self._model is None:
            self._model = DqnModel(
                self.spec, self.dqn_config, self.model_path,
                device=self.dqn_config.get("device_emul", "cpu"),
            ).load()
        return self

    def decide(
        self,
        client_id: str,
        placement: Mapping[str, object],
        local_intelligence: Mapping[str, object] | None = None,
        cooldowns: Mapping[str, bool] | None = None,
    ) -> tuple[int, dict[str, np.ndarray]]:
        observation = self.observations.build(client_id, placement, local_intelligence, cooldowns)
        self.load()
        assert self._model is not None
        return self._model.predict(observation, deterministic=self.deterministic), observation


def _history(samples: list[dict[str, Any]], window: int, width: int, vector) -> np.ndarray:
    rows = [np.asarray(vector(sample), dtype=np.float32) for sample in samples[-window:]]
    padding = [np.zeros(width, dtype=np.float32) for _ in range(max(window - len(rows), 0))]
    return np.asarray(padding + rows, dtype=np.float32)


def _resource_vector(sample: Mapping[str, object]) -> np.ndarray:
    return np.asarray([
        _ratio(sample.get("cpu_util", sample.get("cpu", 0.0)), 100.0),
        _ratio(sample.get("gpu_util", sample.get("gpu", 0.0)), 100.0),
        _utilization(sample, "vram"),
        _utilization(sample, "ram"),
    ], dtype=np.float32)


def _network_vector(sample: Mapping[str, object], uplink_mbps: object, refs: Mapping[str, object]) -> np.ndarray:
    return np.asarray([
        _norm_mbps(uplink_mbps, refs),
        _norm_mbps(sample.get("downlink_mbps", 0.0), refs),
    ], dtype=np.float32)


def _qoe_vector(sample: Mapping[str, object], refs: Mapping[str, object]) -> np.ndarray:
    rows = [dict(value) for value in dict(sample.get("peer_quality", {})).values()
            if isinstance(value, Mapping)]
    return _mean_qoe_vector(rows, refs)


def _mean_qoe_vector(rows: list[Mapping[str, object]], refs: Mapping[str, object]) -> np.ndarray:
    if not rows:
        return np.zeros(3, dtype=np.float32)
    return np.asarray([
        _ratio(np.mean([_number(row.get("rendering_fps", 0.0)) for row in rows]), refs["fps"]),
        _ratio(np.mean([_number(row.get("e2e_avg_ms", 0.0)) for row in rows]), refs["latency_ms"]),
        _ratio(np.mean([_number(row.get("psnr_avg", 0.0)) for row in rows]), refs["psnr"]),
    ], dtype=np.float32)


def _provided_qoe_history(
    client_id: str,
    receiver_histories: list[list[dict[str, Any]]],
    window: int,
    refs: Mapping[str, object],
) -> np.ndarray:
    """Average receivers' reports of this source, aligning newest windows.

    Each receiver contributes equally, regardless of render sample counts.
    Missing receiver reports are excluded; entirely unavailable rows are zero.
    Like the other histories, rows are oldest first and left-padded with zero.
    """
    rows: list[list[Mapping[str, object]]] = [[] for _ in range(window)]
    for history in receiver_histories:
        recent = history[-window:]
        for index, sample in enumerate(recent, start=window - len(recent)):
            quality = _mapping(sample.get("peer_quality", {})).get(client_id)
            if isinstance(quality, Mapping):
                rows[index].append(quality)
    return np.asarray([_mean_qoe_vector(row, refs) for row in rows], dtype=np.float32)


def _placement_mask(
    placement: Mapping[str, object], cooldowns: Mapping[str, bool] | None = None,
) -> np.ndarray:
    counts = []
    for name, candidates, selected in (
        ("self_pipeline", "task_names", "edge_task_names"),
        ("peer_rendering", "rendering_peer_ids", "edge_rendering_peer_ids"),
        ("personalization", "task_names", "edge_task_names"),
    ):
        pipeline = _mapping(placement.get(name, {}))
        counts.append((len(pipeline.get(selected, ())), len(pipeline.get(candidates, ()))))
    locks = tuple((cooldowns or {}).get(name, False) for name in ("self", "peer", "personalization"))
    return valid_action_mask(tuple(counts), locks).astype(np.float32)


def _request_state(
    placement: Mapping[str, object],
    client_history: list[dict[str, Any]],
    refs: Mapping[str, object],
) -> np.ndarray:
    latest = _mapping(client_history[-1]) if client_history else {}
    capacities = _mapping(latest.get("resources", {}))
    ram_mb = capacities.get("ram_total_mb", 0.0)
    vram_mb = capacities.get("vram_total_mb", 0.0)
    self_pipeline = _mapping(placement.get("self_pipeline", {}))
    peer = _mapping(placement.get("peer_rendering", {}))
    personalization = _mapping(placement.get("personalization", {}))
    return np.asarray([
        _ratio(ram_mb, refs["ram_mb"]),
        _ratio(vram_mb, refs["vram_mb"]),
        _selection_ratio(self_pipeline, "task_names", "edge_task_names"),
        _selection_ratio(peer, "rendering_peer_ids", "edge_rendering_peer_ids"),
        float(bool(_mapping(personalization).get("edge_task_names", ()))),
    ], dtype=np.float32)


def _selection_ratio(sample: Mapping[str, object], candidates_key: str, selected_key: str) -> float:
    candidates = list(sample.get(candidates_key, ()))
    return float(len(list(sample.get(selected_key, ()))) / max(len(candidates), 1))


def _utilization(sample: Mapping[str, object], resource: str) -> float:
    """Normalize live used/total MB; accept old percentage telemetry too."""
    utilization_key = f"{resource}_util"
    if utilization_key in sample:
        return _ratio(sample[utilization_key], 100.0)
    return _ratio(sample.get(f"{resource}_used_mb", 0.0), sample.get(f"{resource}_total_mb", 0.0))


def _norm_mbps(value: object, refs: Mapping[str, object]) -> float:
    return float(np.log1p(max(_number(value), 0.0)) / np.log1p(max(_number(refs["network_mbps"]), 1e-6)))


def _ratio(value: object, reference: object) -> float:
    return max(_number(value), 0.0) / max(_number(reference), 1e-6)


def _number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}
