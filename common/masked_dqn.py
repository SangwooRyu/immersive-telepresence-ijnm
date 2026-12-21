"""SB3 2.9 DQN with placement masking, opt-in for either runtime.

Use model.predict() for action selection and sample_valid_actions() for a
custom loop's warm-up. The mask travels with replay observations, but is
excluded from the Q-network's features. Runtime scheduling stays external.
"""

from collections import OrderedDict

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import DQN as SB3DQN
from stable_baselines3.common.torch_layers import CombinedExtractor
from torch.nn import functional as F

from common.actions import ACTION_MASK_KEY, JOINT_ACTION_SIZE, JOINT_KEEP_ACTION


class MaskedCombinedExtractor(CombinedExtractor):
    """Flatten normal observation fields without treating the mask as input."""

    def __init__(self, observation_space, **kwargs):
        super().__init__(spaces.Dict(OrderedDict(
            (key, space) for key, space in observation_space.spaces.items()
            if key != ACTION_MASK_KEY
        )), **kwargs)


def _action_mask(observation):
    mask = observation[ACTION_MASK_KEY]
    if mask.ndim != 2 or mask.shape[1] != JOINT_ACTION_SIZE:
        raise ValueError("valid_action_mask must have shape (batch, 27)")
    if not torch.all((mask == 0) | (mask == 1)) or not torch.all(mask[:, JOINT_KEEP_ACTION] == 1):
        raise ValueError("valid_action_mask must be binary and allow joint keep")
    return mask.bool()


class ConfigurableDQN(SB3DQN):
    """SB3 DQN with optional Double DQN targets, with or without masking."""

    def __init__(self, *args, double_q=False, use_change_replay=False, change_sample_ratio=0.25, **kwargs):
        # SB3 saves this attribute; old checkpoints default to ordinary DQN.
        self.double_q = bool(double_q)
        self.use_change_replay = bool(use_change_replay)
        self.change_sample_ratio = change_sample_ratio
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        if self.use_change_replay:
            from common.change_replay import ChangeReplayBuffer

            if self.n_steps != 1:
                raise ValueError("change replay requires one-step transitions")
            self.replay_buffer_class = ChangeReplayBuffer
            self.replay_buffer_kwargs["change_sample_ratio"] = self.change_sample_ratio
        super()._setup_model()

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        use_mask = isinstance(self.observation_space, spaces.Dict) and ACTION_MASK_KEY in self.observation_space.spaces
        losses = []
        for _ in range(gradient_steps):
            replay = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            if use_mask and not torch.all(_action_mask(replay.observations).gather(1, replay.actions.long())):
                raise ValueError("replay contains an action invalid for its observation")
            with torch.no_grad():
                next_q = self.q_net_target(replay.next_observations)
                mask = _action_mask(replay.next_observations) if use_mask else None
                if self.double_q:
                    online_q = self.q_net(replay.next_observations)
                    if mask is not None:
                        online_q = online_q.masked_fill(~mask, -torch.inf)
                    next_actions = online_q.argmax(dim=1, keepdim=True)
                    next_q = next_q.gather(1, next_actions)
                else:
                    if mask is not None:
                        next_q = next_q.masked_fill(~mask, -torch.inf)
                    next_q = next_q.max(dim=1, keepdim=True).values
                discounts = replay.discounts if replay.discounts is not None else self.gamma
                target = replay.rewards + (1 - replay.dones) * discounts * next_q
            current_q = self.q_net(replay.observations).gather(1, replay.actions.long())
            loss = F.smooth_l1_loss(current_q, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


class MaskedDQN(ConfigurableDQN):
    """Mask greedy selection, epsilon exploration, warm-up, and TD targets.

    Raw Q-values remain finite: masking is applied only when selecting/maxing
    actions. Direct policy.predict() bypasses this class's masking.
    """

    def _setup_model(self):
        if not isinstance(self.observation_space, spaces.Dict) or ACTION_MASK_KEY not in self.observation_space.spaces:
            raise ValueError("MaskedDQN requires a Dict observation with valid_action_mask")
        if self.observation_space[ACTION_MASK_KEY].shape != (JOINT_ACTION_SIZE,) or self.action_space.n != JOINT_ACTION_SIZE:
            raise ValueError("MaskedDQN requires 27 actions and a 27-element mask")
        self.policy_kwargs.setdefault("features_extractor_class", MaskedCombinedExtractor)
        super()._setup_model()
        if not isinstance(self.q_net.features_extractor, MaskedCombinedExtractor):
            raise ValueError("MaskedDQN requires MaskedCombinedExtractor")

    def sample_valid_actions(self, observation):
        """Uniform valid actions, returning a scalar array or a batch array."""
        observation, vectorized = self.policy.obs_to_tensor(observation)
        mask = _action_mask(observation).cpu().numpy()
        actions = np.array([np.random.choice(np.flatnonzero(row)) for row in mask])
        return actions if vectorized else actions.reshape(())

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if not deterministic and np.random.rand() < self.exploration_rate:
            return self.sample_valid_actions(observation), state
        self.policy.set_training_mode(False)
        observation, vectorized = self.policy.obs_to_tensor(observation)
        with torch.no_grad():
            mask = _action_mask(observation)
            actions = self.q_net(observation).masked_fill(~mask, -torch.inf).argmax(dim=1)
        actions = actions.cpu().numpy()
        return (actions if vectorized else actions.reshape(())), state

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.num_timesteps < learning_starts:
            actions = self.sample_valid_actions(self._last_obs)
        else:
            actions, _ = self.predict(self._last_obs, deterministic=False)
        return actions, actions
