import argparse
import json
import os
from pathlib import Path
import shutil
import time
from dataclasses import asdict
from datetime import datetime

import numpy as np
import yaml
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.logger import configure

from common.config import (
    DEFAULT_RUNTIME_CONFIG_PATH,
    load_personalization_config,
    load_yaml_config,
)
from common.dqn import get_dqn_class

try:
    from .env import TelepresenceSimEnv
    from .profile_manager import ProfileManager
    from .dashboard import DashboardServer
    from .validation import select_best_checkpoint, validate_validation_config
except ImportError:
    from env import TelepresenceSimEnv
    from profile_manager import ProfileManager
    from dashboard import DashboardServer
    from validation import select_best_checkpoint, validate_validation_config


cfg = load_yaml_config(DEFAULT_RUNTIME_CONFIG_PATH)
cfg["personalization"] = load_personalization_config()


def train(
    model,
    env,
    episodes: int,
    reward_path=None,
    live_metrics_path=None,
    debug_callback=None,
    checkpoint_dir=None,
) -> int:
    transitions = 0
    decision_steps = 0
    sim_env = env.unwrapped
    dqn_hyperparameters = cfg["dqn"]["hyperparameters"]
    reward_cfg = cfg["dqn"]["reward"]
    simulation_cfg = cfg["simulation"]
    checkpoint_every = None
    if simulation_cfg.get("validation", {}).get("use_validation", False) and checkpoint_dir is not None:
        checkpoint_every = simulation_cfg["validation"]["every_n_episode"]
        if isinstance(checkpoint_every, bool) or not isinstance(checkpoint_every, int) or checkpoint_every < 1:
            raise ValueError("simulation.validation.every_n_episode must be a positive integer")
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    request_cfg = cfg["placement"]["request"]
    request_interval_steps = max(
        1, int(round(float(request_cfg["interval_sec"]) * 1000.0 / float(simulation_cfg["timestep_ms"])))
    )
    reward_file = open(reward_path, "w", encoding="utf-8") if reward_path else None
    live_file = (
        open(live_metrics_path, "w", encoding="utf-8")
        if live_metrics_path
        else None
    )
    def write_live_metrics(episode, interval, outcomes):
        if live_file is None or not outcomes:
            return
        reward_cfg = cfg["dqn"]["reward"]
        component_names = ("received_qoe", "provided_qoe", "resource_violation")
        component_values = {name: 0.0 for name in component_names}
        rewards = []
        for client_idx, outcome in enumerate(outcomes):
            received_qoe = float(outcome["received_qoe"])
            provided_qoe = float(outcome["provided_qoe"])
            resource_violation = float(outcome["resource_violation"])
            component_values["received_qoe"] += reward_cfg["w_received_qoe"] * received_qoe
            component_values["provided_qoe"] += reward_cfg["w_provided_qoe"] * provided_qoe
            component_values["resource_violation"] -= reward_cfg["w_resource_violation"] * resource_violation
            rewards.append(
                reward_cfg["w_received_qoe"] * received_qoe
                + reward_cfg["w_provided_qoe"] * provided_qoe
            )
        count = max(len(outcomes), 1)
        live_file.write(json.dumps({
            "episode": episode,
            "interval": interval,
            "time_ms": interval * cfg["simulation"]["timestep_ms"],
            "mean_reward": float(np.mean(rewards)),
            "components": {
                name: value / count for name, value in component_values.items()
            },
        }, separators=(",", ":")) + "\n")
        # Metrics are emitted only once per telemetry window.
        live_file.flush()

    def advance_dqn_step():
        """Advance SB3 DQN schedules after one placement decision."""

        estimated_total_decisions = max(
            int(dqn_hyperparameters["estimated_total_decisions"]),
            1,
        )

        model._current_progress_remaining = max(
            0.0,
            1.0 - decision_steps / estimated_total_decisions,
        )

        model._on_step()

    def finalize_pending(sample, client_idx, next_obs, done=False):
        nonlocal transitions, episode_reward_sum, episode_reward_count, episode_outcome_count
        reward = sim_env.compute_client_reward(
            client_idx=client_idx,
            decision=sample,
            next_obs=next_obs,
        )
        episode_reward_sum += float(reward)
        episode_reward_count += 1
        for outcome in sample.get("outcomes", []):
            episode_outcome_count += 1
            component_sums["received_qoe"] += reward_cfg["w_received_qoe"] * outcome["received_qoe"]
            component_sums["provided_qoe"] += reward_cfg["w_provided_qoe"] * outcome["provided_qoe"]
            component_sums["resource_violation"] -= reward_cfg["w_resource_violation"] * outcome["resource_violation"]
        model.replay_buffer.add(
            sample["observation"],
            next_obs,
            np.array([sample["action"]]),
            np.array([reward], dtype=np.float32),
            np.array([done]),
            [{"placement_changed": sample["placement_changed"]}],
        )
        model.num_timesteps += 1
        transitions += 1
        if (
            transitions > dqn_hyperparameters["learning_starts"]
            and model.replay_buffer.size() >= dqn_hyperparameters["batch_size"]
            and transitions % dqn_hyperparameters["train_interval_transitions"] == 0
        ):
            model.train(
                gradient_steps=dqn_hyperparameters["gradient_steps"],
                batch_size=dqn_hyperparameters["batch_size"],
            )

    for episode in range(episodes):
        obs, _ = env.reset(seed=cfg["seed"] + episode)
        pending = {}
        episode_reward_sum = 0.0
        episode_reward_count = 0
        episode_outcome_count = 0
        component_sums = {name: 0.0 for name in ("received_qoe", "provided_qoe", "resource_violation")}
        for iteration in range(cfg["simulation"]["episode_length"]):
            # Decisions are handled before the physical interval. They do
            # not advance simulation time, matching the emulation control
            # plane where placement requests are control events.
            while sim_env.has_pending_requests:
                request = sim_env.pop_request()
                client_idx = int(request["client_idx"])
                samples = pending.get(client_idx, [])
                previous_sample = samples[-1] if samples else None
                if previous_sample is not None:
                    elapsed_steps = (
                        sim_env.sim_step
                        - int(previous_sample["decision_sim_step"])
                    )
                    if elapsed_steps < request_interval_steps:
                        # State-change requests can arrive before the minimum
                        # reward/decision window. Keep the existing action
                        # active so its transition is not split too early.
                        continue
                decision_obs = sim_env.get_client_observation(
                    client_idx,
                    request=request,
                )
                # Locked pipelines permit keep through the observation mask;
                # other pipelines can still change at this decision.
                remaining = []
                for sample in samples:
                    if sim_env.edge.sim_time_ms >= sample["reward_ready_at_ms"]:
                        finalize_pending(sample, client_idx, decision_obs)
                    else:
                        remaining.append(sample)
                pending[client_idx] = remaining
                # advance_dqn_step()
                if decision_steps < dqn_hyperparameters["learning_starts"]:
                    # Match SB3's rollout warm-up: collect random actions
                    # before relying on the policy network for exploration.
                    action = (
                        model.sample_valid_actions(decision_obs)
                        if sim_env.observation_spec.use_action_mask
                        else sim_env.action_space.sample()
                    )
                else:
                    action, _ = model.predict(decision_obs, deterministic=False)
                action = int(np.asarray(action).item())
                decision_steps += 1
                advance_dqn_step()
                result = sim_env.apply_action(action, client_idx=client_idx)
                # Snapshot this action's own cooldown; later actions must not
                # extend the reward window of an earlier request.
                reward_ready_at_ms = sim_env.edge.sim_time_ms
                if "cooldown_started" in result["lock_status"].values():
                    reward_ready_at_ms += max(float(cfg["placement"]["cooldown_sec"]), 0.0) * 1000.0
                remaining.append({
                    "observation": decision_obs,
                    "action": action,
                    "placement_changed": "cooldown_started" in result["lock_status"].values(),
                    "decision_sim_step": sim_env.sim_step,
                    "reward_ready_at_ms": reward_ready_at_ms,
                    "outcomes": [],
                })

            # Exactly one physical interval is advanced per outer-loop
            # iteration, including intervals with no placement request.
            obs, client_outcomes, terminated, truncated, info = (
                sim_env.advance_physical_interval()
            )
            if info["telemetry_recorded"]:
                for client_idx, samples in pending.items():
                    if client_idx < len(client_outcomes):
                        for sample in samples:
                            sample["outcomes"].append(client_outcomes[client_idx])
                write_live_metrics(episode, iteration + 1, client_outcomes)
            if debug_callback is not None:
                debug_callback(
                    episode=episode,
                    interval=iteration + 1,
                    env=sim_env,
                    outcomes=client_outcomes,
                )
            if terminated or truncated:
                break

        for client_idx, samples in pending.items():
            for sample in samples:
                finalize_pending(
                    sample, client_idx, sim_env.get_client_observation(client_idx), done=True,
                )
        if reward_file is not None:
            reward_file.write(json.dumps({
                "episode": episode,
                "episode_mean_reward": episode_reward_sum / max(episode_reward_count, 1),
                "components": {
                    name: value / max(episode_outcome_count, 1)
                    for name, value in component_sums.items()
                },
            }) + "\n")
            reward_file.flush()
        if checkpoint_every is not None and (
            (episode + 1) % checkpoint_every == 0 or episode + 1 == episodes
        ):
            checkpoint_path = checkpoint_dir / f"episode_{episode + 1:06d}.zip"
            model.save(str(checkpoint_path))
            print(f"[Checkpoint] {checkpoint_path}", flush=True)
        if (episode + 1) % max(1, episodes // 10) == 0:
            print(f"[Training] episode={episode + 1}/{episodes} transitions={transitions} replay={model.replay_buffer.size()}")
    if reward_file is not None:
        reward_file.close()
    if live_file is not None:
        live_file.flush()
        live_file.close()
    return transitions


def main():
    set_random_seed(cfg["seed"])
    simulation_cfg = cfg["simulation"]
    episodes = int(simulation_cfg["train_episodes"])
    if episodes < 1:
        raise ValueError("simulation.train_episodes must be at least 1")
    use_validation = simulation_cfg.get("validation", {}).get("use_validation", False)
    if use_validation:
        validate_validation_config(cfg)
    run_name = datetime.now().strftime("dqn_%Y%m%d_%H%M%S")
    run_dir = os.path.join(simulation_cfg["output_root"], run_name)
    os.makedirs(run_dir, exist_ok=True)
    # Copy config in run dir
    saved_config = {
        **cfg,
        "personalization": json.loads(json.dumps(asdict(cfg["personalization"]), default=str)),
    }
    with open(os.path.join(run_dir, "default.yaml"), "w", encoding="utf-8") as config_file:
        yaml.safe_dump(saved_config, config_file, sort_keys=False)
    # ``drl.model_path`` is the shared/inference model path used by
    # emulation.  A simulation run must always keep its own artifact rather
    # than overwriting whichever model path happens to be configured there.
    model_path = os.path.join(run_dir, "model")
    reward_path = os.path.join(run_dir, "rewards.jsonl")
    live_metrics_path = os.path.join(run_dir, "live_metrics.jsonl")
    checkpoint_dir = Path(run_dir) / "checkpoints" if use_validation else None

    profile_manager = ProfileManager(
        simulation_cfg["profile"]["root"],
        int(simulation_cfg["max_num_clients"]),
    )
    base_env = TelepresenceSimEnv(cfg, profile_manager)
    env = base_env
    env.reset(seed=cfg["seed"])
    dashboard = None
    dashboard_cfg = simulation_cfg["dashboard"]
    if dashboard_cfg["enable"]:
        dashboard = DashboardServer(
            rewards_path=reward_path,
            live_metrics_path=live_metrics_path,
            experiment={
                "run_name": run_name,
                "train_episodes": episodes,
                "episode_length": simulation_cfg["episode_length"],
                "timestep_ms": simulation_cfg["timestep_ms"],
                "max_num_clients": simulation_cfg["max_num_clients"],
                "status": "training",
            },
            host=dashboard_cfg["host"],
            port=dashboard_cfg["port"],
        ).start()
        print(f"[Dashboard] {dashboard.url}")

    dqn_hyperparameters = cfg["dqn"]["hyperparameters"]
    model_type = get_dqn_class(base_env.observation_spec.use_action_mask)
    model = model_type(
        "MultiInputPolicy",
        env,
        double_q=cfg["dqn"].get("double_q", False),
        use_change_replay=cfg["dqn"].get("use_change_replay", False),
        change_sample_ratio=cfg["dqn"].get("change_sample_ratio", 0.25),
        learning_rate=dqn_hyperparameters["learning_rate"],
        buffer_size=dqn_hyperparameters["buffer_size"],
        learning_starts=dqn_hyperparameters["learning_starts"],
        batch_size=dqn_hyperparameters["batch_size"],
        gamma=dqn_hyperparameters["gamma"],
        target_update_interval=dqn_hyperparameters["target_update_interval"],
        exploration_fraction=dqn_hyperparameters["exploration_fraction"],
        exploration_initial_eps=dqn_hyperparameters["exploration_initial_eps"],
        exploration_final_eps=dqn_hyperparameters["exploration_final_eps"],
        device=cfg["dqn"].get("device_simul", "auto"),
        seed=cfg["seed"],
        verbose=1,
    )

    # model.train() is called directly below, so initialize SB3's logger
    # normally installed by model.learn().
    model.set_logger(configure(format_strings=[]))
    print(f"--- Starting DQN training: episodes={episodes} ---")
    started = time.perf_counter()
    transitions = train(
        model,
        env,
        episodes,
        reward_path=reward_path,
        live_metrics_path=live_metrics_path,
        checkpoint_dir=checkpoint_dir,
    )
    print(f"--- Completed: transitions={transitions}, seconds={time.perf_counter() - started:.1f} ---", flush=True)
    latest_path = os.path.join(simulation_cfg["output_root"], "latest", "model")
    if use_validation:
        if dashboard is not None:
            dashboard.experiment["status"] = "validating"
        print("--- Starting validation ---", flush=True)
        validation_started = time.perf_counter()
        best_checkpoint = select_best_checkpoint(
            cfg, profile_manager, sorted(checkpoint_dir.glob("episode_*.zip")), Path(run_dir),
        )
        print(f"--- Validation completed: seconds={time.perf_counter() - validation_started:.1f} ---", flush=True)
        shutil.copyfile(best_checkpoint, model_path + ".zip")
    else:
        model.save(model_path)
    os.makedirs(os.path.dirname(latest_path), exist_ok=True)
    shutil.copyfile(model_path + ".zip", latest_path + ".zip")
    print(f"[Model] {model_path}")
    print(f"[Model] shared emulation path: {latest_path}")
    if dashboard is not None:
        dashboard.experiment["status"] = "completed"
    if dashboard is not None and cfg["simulation"]["dashboard"]["keep_alive_after_simulation"]:
        print("[Dashboard] Training finished; press Ctrl-C to stop the dashboard.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            dashboard.stop()


if __name__ == "__main__":
    main()
