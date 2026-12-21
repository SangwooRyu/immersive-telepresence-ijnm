"""Dict replay with an additional buffer for actual placement changes."""

import torch
from stable_baselines3.common.buffers import DictReplayBuffer


class ChangeReplayBuffer(DictReplayBuffer):
    """Keep all transitions, reserving part of each batch for changes.

    Runtimes mark actual changes with ``infos[i]["placement_changed"]``.
    Both buffers sample with replacement, like SB3's standard replay buffer.
    """

    def __init__(
        self, buffer_size, observation_space, action_space, device="auto",
        n_envs=1, optimize_memory_usage=False, handle_timeout_termination=True,
        change_sample_ratio=0.25,
    ):
        if isinstance(change_sample_ratio, bool) or not 0 <= change_sample_ratio <= 1:
            raise ValueError("change_sample_ratio must be between 0 and 1")
        self.change_sample_ratio = float(change_sample_ratio)
        super().__init__(
            buffer_size, observation_space, action_space, device, n_envs,
            optimize_memory_usage, handle_timeout_termination,
        )
        self.change_buffer = DictReplayBuffer(
            buffer_size, observation_space, action_space, device, n_envs=1,
            handle_timeout_termination=handle_timeout_termination,
        )

    def add(self, obs, next_obs, action, reward, done, infos):
        index = self.pos
        super().add(obs, next_obs, action, reward, done, infos)
        for env_index, info in enumerate(infos):
            if info.get("placement_changed", False):
                self.change_buffer.add(
                    {key: value[index, env_index] for key, value in self.observations.items()},
                    {key: value[index, env_index] for key, value in self.next_observations.items()},
                    self.actions[index, env_index], self.rewards[index, env_index],
                    self.dones[index, env_index], [info],
                )

    def reset(self):
        super().reset()
        self.change_buffer.reset()

    def sample(self, batch_size, env=None):
        change_count = int(batch_size * self.change_sample_ratio)
        if change_count == 0 or self.change_buffer.size() == 0:
            return super().sample(batch_size, env=env)
        # SB3 may move a loaded replay buffer to a different device.
        self.change_buffer.device = self.device
        changed = self.change_buffer.sample(change_count, env=env)
        if change_count == batch_size:
            return changed
        regular = super().sample(batch_size - change_count, env=env)

        def concatenate(first, second):
            if isinstance(first, dict):
                return {key: concatenate(first[key], second[key]) for key in first}
            if first is None:
                return None
            return torch.cat((first, second), dim=0)

        return type(changed)(*(concatenate(first, second) for first, second in zip(changed, regular)))
