import csv
import json
import os

from stable_baselines3.common.callbacks import BaseCallback


class RewardComponentLogger(BaseCallback):
    def __init__(self, csv_path, jsonl_path=None, episode_jsonl_path=None):
        super().__init__()
        self.csv_path = csv_path
        self.jsonl_path = jsonl_path
        self.episode_jsonl_path = episode_jsonl_path
        self.file = None
        self.jsonl_file = None
        self.episode_jsonl_file = None
        self.writer = None
        self.current_episode = 0
        self.prev_sim_step = None
        self.global_sim_step = 0
        self.episode_reward_sum = 0.0
        self.episode_reward_count = 0
        self.fields = [
            "ppo_step",
            "episode",
            "global_sim_step",
            "sim_step",
            "decision_sim_step",
            "autonomous_no_request_intervals",
            "reward",
            "episode_reward_sum",
            "episode_reward_count",
            "episode_mean_reward",
            "episode_done",
            "normalized_current_quality",
            "achieved_fps",
            "normalized_fps",
            "normalized_qoe_delta",
            "normalized_latency_violation",
            "constraint_violation",
            "avg_e2e_latency_ms",
            "migration_delay_ms",
            "avatar_update_sync_mbit",
            "avatar_update_sync_ms",
            "target_latency_ms",
            "deadline_miss_ms",
            "deadline_miss_percent",
            "num_client_offloading_requests",
            "num_offloaded_tasks",
        ]

    def _on_training_start(self):
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        self.file = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()
        self.current_episode = 0
        self.prev_sim_step = None
        self.global_sim_step = 0
        self.episode_reward_sum = 0.0
        self.episode_reward_count = 0
        if self.jsonl_path is not None:
            os.makedirs(os.path.dirname(self.jsonl_path), exist_ok=True)
            self.jsonl_file = open(self.jsonl_path, "w")
        if self.episode_jsonl_path is not None:
            os.makedirs(os.path.dirname(self.episode_jsonl_path), exist_ok=True)
            self.episode_jsonl_file = open(self.episode_jsonl_path, "w")

    def _on_step(self):
        dones = self.locals.get("dones", [])
        for idx, info in enumerate(self.locals.get("infos", [])):
            if info.get("decision_phase", False):
                continue
            if "normalized_current_quality" not in info:
                continue

            sim_step = int(info.get("sim_step", self.training_env.get_attr("runtime")[0].current_step))
            if self.prev_sim_step is None:
                self.global_sim_step = sim_step
            else:
                if sim_step >= self.prev_sim_step:
                    self.global_sim_step += sim_step - self.prev_sim_step
                else:
                    self.global_sim_step += sim_step
            self.prev_sim_step = sim_step
            reward = float(info.get("reward", 0.0))
            self.episode_reward_sum += reward
            self.episode_reward_count += 1
            row = {
                "ppo_step": self.num_timesteps,
                "episode": self.current_episode,
                "global_sim_step": self.global_sim_step,
                "sim_step": sim_step,
                "decision_sim_step": info.get("decision_sim_step", ""),
                "autonomous_no_request_intervals": info.get("autonomous_no_request_intervals", 0),
                "episode_reward_sum": self.episode_reward_sum,
                "episode_reward_count": self.episode_reward_count,
                "episode_mean_reward": self.episode_reward_sum / max(self.episode_reward_count, 1),
                "episode_done": bool(idx < len(dones) and dones[idx]),
            }
            for field in self.fields:
                if field in row:
                    continue
                row[field] = info.get(field, "")
            self.writer.writerow(row)
            if self.jsonl_file is not None:
                self.jsonl_file.write(json.dumps(self._build_snapshot(row, info)) + "\n")
                self.jsonl_file.flush()
            self.file.flush()
            if row["episode_done"]:
                if self.episode_jsonl_file is not None:
                    self.episode_jsonl_file.write(json.dumps({
                        "episode": row["episode"],
                        "episode_mean_reward": row["episode_mean_reward"],
                    }) + "\n")
                    self.episode_jsonl_file.flush()
                self.current_episode += 1
                self.prev_sim_step = None
                self.episode_reward_sum = 0.0
                self.episode_reward_count = 0
        return True

    def _on_training_end(self):
        if self.file is not None:
            self.file.close()
        if self.jsonl_file is not None:
            self.jsonl_file.close()
        if self.episode_jsonl_file is not None:
            self.episode_jsonl_file.close()

    def _build_snapshot(self, row, info):
        snapshot = dict(row)
        extra_fields = [
            "qoe_values",
            "qoe_deltas",
            "normalized_qoe_deltas",
            "qoe_model_ids",
            "avatar_sync_iterations",
            "vram_usage_percent",
            "compute_usage_percent",
            "ram_usage_percent",
            "client_compute_usage_percent",
            "client_ram_usage_percent",
            "client_vram_usage_percent",
            "client_queue_ms",
            "arrived_frames",
            "admitted_frames",
            "dropped_frames",
            "client_capacity_cpu_percent",
            "client_capacity_ram_mb",
            "client_capacity_vram_mb",
            "bandwidths",
            "task_placements",
            "personalization_placements",
            "personalization_active",
            "personalization_should_run",
            "personalization_offload_needed",
            "placement_locks",
            "current_request_type",
            "current_request_tasks",
            "accepted_request_tasks",
        ]
        for field in extra_fields:
            if field in info:
                snapshot[field] = self._jsonable(info[field])
        return snapshot

    def _jsonable(self, value):
        if hasattr(value, "tolist"):
            return value.tolist()
        if isinstance(value, dict):
            return {k: self._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._jsonable(v) for v in value]
        return value
