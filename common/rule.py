"""Shared interface for rules using the same observation contract as DQN.

Simulation owns threshold optimization; runtimes only supply observations and
load the resulting thresholds. This module does not depend on Optuna,
simulation, or emulation.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np

from common.dqn import ObservationSpec
from common.actions import ACTION_MASK_KEY, KEEP_ACTION, encode_joint_action


class RulePolicy:
    """Deterministic pressure-based placement policy.

    Supply all six named thresholds, for example from Optuna's best_params:
    edge_gpu_high, edge_vram_high, client_gpu_high, client_vram_high (ratios),
    fps_low, latency_high (normalized QoE values). The same thresholds apply
    to self, peer, and personalization. No threshold defaults are supplied.

    Observations are unbatched and compared directly in normalized units.
    Both runtimes must use the same normalization settings from default.yaml.
    """

    def __init__(
        self,
        spec: ObservationSpec,
        thresholds: Mapping[str, float] | None = None,
        threshold_path: str = "",
    ) -> None:
        self.spec = spec
        self.threshold_path = threshold_path
        self.thresholds = dict(thresholds) if thresholds is not None else {}

    def load(self) -> RulePolicy:
        """Load normalized thresholds from JSON."""
        if not self.threshold_path:
            raise ValueError("Rule policy requires threshold_path to load thresholds")
        with Path(self.threshold_path).open(encoding="utf-8") as stream:
            artifact = json.load(stream)
        self.thresholds = artifact["thresholds"]
        return self

    def save(self, path: str | Path) -> None:
        """Save normalized thresholds without runtime or optimizer state."""
        artifact = {"thresholds": self.thresholds}
        Path(path).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    def predict(self, observation: Mapping[str, np.ndarray], deterministic: bool = True) -> int:
        """Return one joint action, using the same call signature as DqnModel.

        Rules are always deterministic and respect a supplied placement mask.
        """
        del deterministic
        edge_pressure, client_resource_pressure, qoe_pressure = self._compute_pressure(observation)
        actions = [
            self._decide_loop(current, 1.0, edge_pressure, client_resource_pressure, qoe_pressure)
            for current in observation["request_state"][2:5]  # self, peer, pers
        ]
        if ACTION_MASK_KEY in observation:
            mask = observation[ACTION_MASK_KEY].reshape(3, 3, 3)
            for index, action in enumerate(actions):
                component_mask = mask.any(axis=tuple(axis for axis in range(3) if axis != index))
                if not component_mask[action]:
                    actions[index] = KEEP_ACTION
        return encode_joint_action(*actions)

    def _compute_pressure(self, observation: Mapping[str, np.ndarray]) -> tuple[bool, bool, bool]:
        # History index: -1 = latest sample, -2 = previous sample.
        # Histories are oldest first; unavailable leading samples are zero-padded.

        # observation["edge_status_history"][-1, 0]: Edge CPU utilization ratio
        # observation["edge_status_history"][-1, 1]: Edge GPU utilization ratio
        # observation["edge_status_history"][-1, 2]: Edge VRAM utilization ratio
        # observation["edge_status_history"][-1, 3]: Edge RAM utilization ratio

        # observation["target_client_resource_history"][-1, 0]: Client CPU utilization ratio
        # observation["target_client_resource_history"][-1, 1]: Client GPU utilization ratio
        # observation["target_client_resource_history"][-1, 2]: Client VRAM utilization ratio
        # observation["target_client_resource_history"][-1, 3]: Client RAM utilization ratio

        # observation["target_client_network_history"][-1, 0]: Normalized uplink throughput
        # observation["target_client_network_history"][-1, 1]: Normalized downlink throughput
        # Network normalization: log1p(throughput_mbps) / log1p(ref_value["network_mbps"])

        # observation["target_client_qoe_history"][-1, 0]: Mean peer rendering FPS / ref_value["fps"]
        # observation["target_client_qoe_history"][-1, 1]: Mean peer E2E latency (ms) / ref_value["latency_ms"]
        # observation["target_client_qoe_history"][-1, 2]: Mean peer PSNR (dB) / ref_value["psnr"]

        # observation["client_count"][0]: Active client count / ref_value["client_count"]
        # observation["request_state"][0]: Client RAM capacity (MB) / ref_value["ram_mb"]
        # observation["request_state"][1]: Client VRAM capacity (MB) / ref_value["vram_mb"]
        # observation["request_state"][2]: Self tasks at Edge / total self tasks
        # observation["request_state"][3]: Rendering peers at Edge / total rendering peers
        # observation["request_state"][4]: Personalization at Edge (1) or Local (0)
        # Placement ratios use maximum=1 for each loop's boundary checks.

        # observation["valid_action_mask"][action]: Joint action allowed (1) or blocked (0)
        # valid_action_mask is present only when spec.use_action_mask is True.
        edge = observation["edge_status_history"][-1]
        client = observation["target_client_resource_history"][-1]
        qoe = observation["target_client_qoe_history"][-1]
        thresholds = self.thresholds
        edge_pressure = (
            edge[1] >= thresholds["edge_gpu_high"]
            or edge[2] >= thresholds["edge_vram_high"]
        )
        client_resource_pressure = (
            client[1] >= thresholds["client_gpu_high"]
            or client[2] >= thresholds["client_vram_high"]
        )
        qoe_pressure = (
            qoe[0] <= thresholds["fps_low"]
            or qoe[1] >= thresholds["latency_high"]
        )

        # All three loops share the latest client resources and peer-average QoE.
        return bool(edge_pressure), bool(client_resource_pressure), bool(qoe_pressure)

    @staticmethod
    def _decide_loop(
        current: float,
        maximum: float,
        edge_pressure: bool,
        client_resource_pressure: bool,
        qoe_pressure: bool,
    ) -> int:
        if edge_pressure and current > 0:
            return 0  # reduce_edge
        if (client_resource_pressure or qoe_pressure) and current < maximum:
            return 2  # expand_edge
        return KEEP_ACTION
