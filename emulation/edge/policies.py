"""Placement-policy selection owned by the Edge runtime.

This module deliberately only selects a policy.  Placement requests and the
action logic that consumes them are introduced separately, so policy selection
does not become coupled to the transport layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from common.actions import JOINT_ACTION_SIZE, JOINT_KEEP_ACTION
from common.dqn import ObservationSpec
from common.mixed_policy import resolve_fixed_placements
from common.rule import RulePolicy as SharedRulePolicy
from emulation.edge.drl import EmulationDqn, ResourceMonitorObservationBuilder
from emulation.edge.resource_monitor import ResourceMonitor

SUPPORTED_POLICY_MODES = (
    "all-local",
    "all-edge",
    "self-edge",
    "peer-edge",
    "pers-edge",
    "rule",
    "dqn-train",
    "dqn-test",
    "fixed",
    "mixed-N",
)


@dataclass(frozen=True)
class EdgePolicyConfig:
    """The configured Edge placement-policy identity and optional model."""

    mode: str = "all-local"
    model_path: str = ""
    fixed_action: int = JOINT_KEEP_ACTION
    deterministic: bool = True
    threshold_path: str = ""


@dataclass(frozen=True)
class PlacementDecision:
    """A policy action and optional instructions for placement application."""

    action: int
    metadata: dict[str, Any] = field(default_factory=dict)


class PlacementPolicy:
    """Base type for a policy selected for one Edge runtime."""

    mode = ""

    def __init__(
        self,
        config: EdgePolicyConfig,
        resource_monitor: ResourceMonitor | None = None,
        dqn_config: Mapping[str, object] | None = None,
    ) -> None:
        self.config = config
        self.resource_monitor = resource_monitor
        self.dqn_config = dict(dqn_config or {})

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        """Return the neutral action until dynamic policies are implemented."""
        del request
        return PlacementDecision(action=JOINT_KEEP_ACTION, metadata={"policy_mode": self.mode})

    def warm_up(self) -> None:
        """Prepare policy dependencies before the experiment can start."""


class AllLocalPolicy(PlacementPolicy):
    mode = "all-local"

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        del request
        return _fixed_placement_decision(self.mode)


class AllEdgePolicy(PlacementPolicy):
    mode = "all-edge"

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        del request
        return _fixed_placement_decision(self.mode)


class SelfEdgePolicy(PlacementPolicy):
    mode = "self-edge"

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        del request
        return _fixed_placement_decision(self.mode)


class PeerEdgePolicy(PlacementPolicy):
    mode = "peer-edge"

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        del request
        return _fixed_placement_decision(self.mode)


class PersonalizationEdgePolicy(PlacementPolicy):
    mode = "pers-edge"

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        del request
        return _fixed_placement_decision(self.mode)


class MixedPolicy(PlacementPolicy):
    """Apply a fixed placement per client, ordered by the server config."""

    def __init__(self, config: EdgePolicyConfig, client_ids: tuple[str, ...]) -> None:
        super().__init__(config)
        self.mode = config.mode
        self._placements = resolve_fixed_placements(self.mode, client_ids)

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        client_id = str(request.get("client_id", ""))
        if client_id not in self._placements:
            raise ValueError(f"{self.mode}: unknown client_id {client_id!r}")
        decision = _fixed_placement_decision(self._placements[client_id])
        decision.metadata["policy_mode"] = self.mode
        return decision


class RulePolicy(PlacementPolicy):
    """Apply simulation-optimized thresholds to the shared live observation."""

    mode = "rule"

    def __init__(self, config, resource_monitor=None, dqn_config=None) -> None:
        super().__init__(config, resource_monitor, dqn_config)
        self._rule: SharedRulePolicy | None = None
        self._observations: ResourceMonitorObservationBuilder | None = None

    def warm_up(self) -> None:
        self._get_rule()

    def _get_rule(self) -> SharedRulePolicy:
        if self._rule is None:
            if self.resource_monitor is None:
                raise RuntimeError("Rule policy requires an Edge ResourceMonitor")
            if not self.config.threshold_path:
                raise ValueError("rule requires runtime.edge_policy.threshold_path")
            spec = ObservationSpec.from_dqn_config(self.dqn_config)
            rule = SharedRulePolicy(spec, threshold_path=self.config.threshold_path).load()
            self._observations = ResourceMonitorObservationBuilder(
                self.resource_monitor, spec, self.dqn_config,
            )
            self._rule = rule
        return self._rule

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        rule = self._get_rule()
        client_id = str(request.get("client_id", ""))
        placement = request.get("placement", {})
        if not client_id or not isinstance(placement, Mapping):
            raise ValueError("Rule policy requires client_id and placement")
        observation = self._observations.build(client_id, placement, cooldowns=request.get("cooldowns"))
        return PlacementDecision(
            action=rule.predict(observation),
            metadata={
                "policy_mode": self.mode,
                "policy_status": "simulation_thresholds",
                "threshold_path": self.config.threshold_path,
                "observation_keys": list(observation),
            },
        )


class _DqnPolicy(PlacementPolicy):
    """Run a simulation-trained model against live Edge telemetry.

    Despite the retained ``dqn-train`` name for configuration compatibility,
    emulation never trains the model. Training remains owned by simulation.
    """

    def __init__(
        self,
        config: EdgePolicyConfig,
        resource_monitor: ResourceMonitor | None = None,
        dqn_config: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(config, resource_monitor, dqn_config)
        self._dqn: EmulationDqn | None = None

    def warm_up(self) -> None:
        """Load the inference artifact before client readiness is announced."""
        self._get_dqn().load()

    def _get_dqn(self) -> EmulationDqn:
        if self.resource_monitor is None:
            raise RuntimeError("DQN policy requires an Edge ResourceMonitor")
        if not self.config.model_path:
            raise ValueError(f"{self.mode} requires runtime.edge_policy.model_path")
        if self._dqn is None:
            self._dqn = EmulationDqn(
                self.resource_monitor,
                self.config.model_path,
                self.dqn_config,
                deterministic=self.config.deterministic,
            )
        return self._dqn

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        dqn = self._get_dqn()
        client_id = str(request.get("client_id", ""))
        placement = request.get("placement", {})
        if not client_id or not isinstance(placement, Mapping):
            raise ValueError("DQN policy requires client_id and placement")
        local_intelligence = request.get("local_intelligence", {})
        if not isinstance(local_intelligence, Mapping):
            local_intelligence = {}
        action, observation = dqn.decide(
            client_id, placement, local_intelligence, cooldowns=request.get("cooldowns"),
        )
        return PlacementDecision(
            action=action,
            metadata={
                "policy_mode": self.mode,
                "policy_status": "simulation_model",
                "model_path": self.config.model_path,
                "deterministic": self.config.deterministic,
                "observation_keys": list(observation),
            },
        )


class DqnTrainPolicy(_DqnPolicy):
    mode = "dqn-train"


class DqnTestPolicy(_DqnPolicy):
    mode = "dqn-test"


class FixedPolicy(PlacementPolicy):
    """Apply one configured joint action at every placement decision."""

    mode = "fixed"

    def decide(self, request: Mapping[str, object]) -> PlacementDecision:
        del request
        return PlacementDecision(
            action=self.config.fixed_action,
            metadata={
                "policy_mode": self.mode,
                "policy_status": "fixed_action",
                "fixed_action": self.config.fixed_action,
            },
        )


POLICY_REGISTRY = {
    policy.mode: policy
    for policy in (
        AllLocalPolicy,
        AllEdgePolicy,
        SelfEdgePolicy,
        PeerEdgePolicy,
        PersonalizationEdgePolicy,
        RulePolicy,
        DqnTrainPolicy,
        DqnTestPolicy,
        FixedPolicy,
    )
}


def build_edge_policy(
    raw_config: Mapping[str, object] | None = None,
    resource_monitor: ResourceMonitor | None = None,
    dqn_config: Mapping[str, object] | None = None,
    client_ids: tuple[str, ...] = (),
) -> PlacementPolicy:
    """Build the policy selected by ``runtime.edge_policy``.

    Missing configuration remains all-local for compatibility with explicit
    runtime configurations created by existing callers.
    """
    config = _parse_policy_config(raw_config or {})
    if config.mode.startswith("mixed-"):
        return MixedPolicy(config, client_ids)
    try:
        policy_type = POLICY_REGISTRY[config.mode]
    except KeyError as error:
        supported = ", ".join(SUPPORTED_POLICY_MODES)
        raise ValueError(
            f"runtime.edge_policy.mode must be one of: {supported}; got {config.mode!r}"
        ) from error
    return policy_type(
        config,
        resource_monitor=resource_monitor,
        dqn_config=dqn_config,
    )


def _parse_policy_config(raw_config: Mapping[str, object]) -> EdgePolicyConfig:
    mode = raw_config.get("mode", "all-local")
    model_path = raw_config.get("model_path", "")
    threshold_path = raw_config.get("threshold_path", "")
    fixed_action = raw_config.get("fixed_action", JOINT_KEEP_ACTION)
    deterministic = raw_config.get("deterministic", True)
    if not isinstance(mode, str) or not mode:
        raise ValueError("runtime.edge_policy.mode must be a non-empty string")
    if not isinstance(model_path, str):
        raise ValueError("runtime.edge_policy.model_path must be a string")
    if not isinstance(threshold_path, str):
        raise ValueError("runtime.edge_policy.threshold_path must be a string")
    if (
        not isinstance(fixed_action, int)
        or isinstance(fixed_action, bool)
        or not 0 <= fixed_action < JOINT_ACTION_SIZE
    ):
        raise ValueError(
            f"runtime.edge_policy.fixed_action must be an integer in [0, {JOINT_ACTION_SIZE - 1}]"
        )
    if not isinstance(deterministic, bool):
        raise ValueError("runtime.edge_policy.deterministic must be a boolean")
    return EdgePolicyConfig(
        mode=mode,
        model_path=model_path,
        fixed_action=fixed_action,
        deterministic=deterministic,
        threshold_path=threshold_path,
    )


def _fixed_placement_decision(mode: str) -> PlacementDecision:
    """Mark a decision whose final placement must not depend on its action."""
    return PlacementDecision(
        action=JOINT_KEEP_ACTION,
        metadata={
            "policy_mode": mode,
            "policy_status": "fixed_placement",
            "placement_mode": mode,
        },
    )
