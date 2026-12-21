from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from common.actions import ACTION_MASK_KEY, JOINT_ACTION_SIZE, JOINT_KEEP_ACTION
ACTION_SIZE = JOINT_ACTION_SIZE


def get_dqn_class(use_mask: bool):
    if use_mask:
        from common.masked_dqn import MaskedDQN
        return MaskedDQN
    from common.masked_dqn import ConfigurableDQN
    return ConfigurableDQN


@dataclass(frozen=True)
class ObservationSpec:
    """The persisted input contract of simulation-trained DQN models.

    Values are passed explicitly by each runtime from its own configuration;
    this shared type deliberately never reads a runtime config file.
    """

    window_size: int = 5
    use_action_mask: bool = False

    @classmethod
    def from_dqn_config(cls, config: dict[str, Any]) -> "ObservationSpec":
        return cls(
            window_size=int(config["observation_window_size"]),
            use_action_mask=config.get("use_mask", False),
        )

    @property
    def request_state_size(self) -> int:
        # client RAM/VRAM capacity plus current placement state for the
        # self, peer, and personalization loops.
        return 5

    @property
    def space(self):
        observation = {
            "edge_status_history": spaces.Box(0, np.inf, (self.window_size, 4), np.float32),
            "target_client_resource_history": spaces.Box(0, np.inf, (self.window_size, 4), np.float32),
            "target_client_network_history": spaces.Box(0, np.inf, (self.window_size, 2), np.float32),
            "target_client_qoe_history": spaces.Box(0, np.inf, (self.window_size, 3), np.float32),
            "target_client_provided_qoe_history": spaces.Box(0, np.inf, (self.window_size, 3), np.float32),
            "client_count": spaces.Box(0, np.inf, (1,), np.float32),
            "request_state": spaces.Box(-1, 1, (self.request_state_size,), np.float32),
        }
        if self.use_action_mask:
            observation[ACTION_MASK_KEY] = spaces.Box(0, 1, (ACTION_SIZE,), np.float32)
        return spaces.Dict(OrderedDict(observation))


class DummyEnv(gym.Env):
    def __init__(self, spec: ObservationSpec):
        self.observation_space = spec.space
        self.action_space = spaces.Discrete(ACTION_SIZE)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        observation = {key: np.zeros(value.shape, np.float32) for key, value in self.observation_space.spaces.items()}
        if ACTION_MASK_KEY in observation:
            observation[ACTION_MASK_KEY][JOINT_KEEP_ACTION] = 1
        return observation, {}

    def step(self, action):
        obs, info = self.reset()
        return obs, 0.0, False, False, info


class DqnModel:
    """Load a DQN against the shared observation/action-space contract.

    Training ownership intentionally stays with ``simulation``.  Emulation
    only uses this adapter to load a simulation artifact and call ``predict``.
    """
    def __init__(self, spec: ObservationSpec, config: dict[str, Any], model_path: str = "", *, device: str = "cpu"):
        self.spec, self.config, self.model_path = spec, dict(config), model_path
        self.device = device
        self.model = None

    def load(self):
        path = self.model_path
        if path and (Path(path).exists() or Path(f"{path}.zip").exists()):
            model_type = get_dqn_class(self.spec.use_action_mask)
            self.model = model_type.load(path, env=DummyEnv(self.spec), device=self.device)
        else:
            raise FileNotFoundError(f"DQN model not found: {path}")
        return self

    def predict(self, observation, deterministic=True):
        if self.model is None:
            raise RuntimeError("DQN model has not been loaded")
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return int(np.asarray(action).item())
