"""Optimize shared rule-policy thresholds with simulation episodes."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from statistics import mean
import time

import optuna
import yaml

from common.config import DEFAULT_RUNTIME_CONFIG_PATH, load_personalization_config, load_yaml_config
from common.dqn import ObservationSpec
from common.rule import RulePolicy
from simulation.env import TelepresenceSimEnv
from simulation.evaluation import run_fixed_placement_episode
from simulation.profile_manager import ProfileManager


cfg = load_yaml_config(DEFAULT_RUNTIME_CONFIG_PATH)
cfg["personalization"] = load_personalization_config()


def evaluate(policy, env, seeds, intervals, *, fr=False):
    """Evaluate every candidate on the same seeded initial conditions."""
    evaluate_episode = run_fixed_placement_episode
    if fr:
        from simulation.evaluation_fr import run_fixed_placement_episode as evaluate_episode
    rows = []
    for seed in seeds:
        env.reset(seed=seed)
        result = evaluate_episode(
            env, "rule", intervals=intervals, collect_telemetry=False,
            action_selector=lambda current_env, client_idx, request: policy.predict(
                current_env.get_client_observation(client_idx, request=request)
            ),
        )
        rows.append({
            "seed": seed, "node_ids": list(env.active_node_ids),
            "interval_reward": result["interval_reward"],
            "received_qoe": result["interval_received_qoe"],
            "provided_qoe": result["interval_provided_qoe"],
            "resource_penalty": result["interval_resource_penalty"],
            "decisions": result["decisions"],
        })
    return rows


def train(cfg, env, trials, seeds, intervals, run_dir, *, fr=False):
    """Search six thresholds; maximize mean time-averaged episode reward."""
    search_space = cfg["rule"]["optimization"]["search_space"]
    spec = ObservationSpec.from_dqn_config(cfg["dqn"])
    study = optuna.create_study(
        study_name="rule", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg["rule"]["train_seed"]),
        storage=f"sqlite:///{(run_dir / 'study.db').resolve()}",
    )

    def objective(trial):
        thresholds = {name: trial.suggest_float(name, *bounds)
                      for name, bounds in search_space.items()}
        policy = RulePolicy(spec, thresholds)
        rows = evaluate(policy, env, seeds, intervals, fr=fr)
        trial.set_user_attr("episodes", rows)
        score = mean(row["interval_reward"] for row in rows)
        with (run_dir / "rewards.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"trial": trial.number, "mean_reward": score,
                                     "thresholds": thresholds, "episodes": rows}) + "\n")
        return score

    study.optimize(objective, n_trials=trials)
    policy = RulePolicy(spec, study.best_params)
    policy.save(run_dir / "thresholds.json")
    with (run_dir / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "reward", *search_space])
        writer.writeheader()
        for trial in study.trials:
            writer.writerow({"trial": trial.number, "reward": trial.value, **trial.params})
    return policy, study


def main(*, fr=False):
    simulation_cfg = cfg["simulation"]
    optimization_cfg = cfg["rule"]["optimization"]
    trials = int(optimization_cfg["n_trials"])
    episodes = int(optimization_cfg["episodes_per_trial"])
    intervals = int(simulation_cfg["episode_length"])
    if trials < 1 or episodes < 1:
        raise ValueError("rule.optimization trial and episode counts must be at least 1")
    if intervals * float(simulation_cfg["timestep_ms"]) <= float(cfg["telemetry"]["client_telemetry_interval_sec"]) * 1000:
        raise ValueError("simulation.episode_length must be longer than one telemetry interval")
    train_seed = int(cfg["rule"]["train_seed"])
    seeds = [train_seed + index for index in range(episodes)]
    validation_seeds = [train_seed + episodes + index for index in range(episodes)]
    run_name = datetime.now().strftime("rule_%Y%m%d_%H%M%S")
    run_dir = Path(simulation_cfg["output_root"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    saved_config = {**cfg, "personalization": json.loads(json.dumps(asdict(cfg["personalization"]), default=str))}
    (run_dir / "default.yaml").write_text(yaml.safe_dump(saved_config, sort_keys=False), encoding="utf-8")
    (run_dir / "optimization.json").write_text(json.dumps({
        "fr": fr,
        "trials": trials, "intervals": intervals, "seeds": seeds,
        "validation_seeds": validation_seeds,
        "objective": "mean interval_reward", "search_space": optimization_cfg["search_space"],
    }, indent=2) + "\n", encoding="utf-8")
    profiles = ProfileManager(simulation_cfg["profile"]["root"], int(simulation_cfg["max_num_clients"]))
    env = TelepresenceSimEnv(cfg, profiles)
    print(f"--- Starting rule optimization: trials={trials}, episodes_per_trial={episodes} ---")
    started = time.perf_counter()
    policy, study = train(cfg, env, trials, seeds, intervals, run_dir, fr=fr)
    validation = evaluate(policy, env, validation_seeds, intervals, fr=fr)
    validation_score = mean(row["interval_reward"] for row in validation)
    (run_dir / "summary.json").write_text(json.dumps({
        "fr": fr,
        "best_trial": study.best_trial.number, "best_reward": study.best_value,
        "thresholds": policy.thresholds, "validation_reward": validation_score,
        "validation_episodes": validation,
    }, indent=2) + "\n", encoding="utf-8")
    latest_path = Path(simulation_cfg["output_root"]) / "latest" / "thresholds.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    policy.save(latest_path)
    print(f"--- Completed: best_reward={study.best_value:.4f}, validation_reward={validation_score:.4f}, seconds={time.perf_counter() - started:.1f} ---")
    print(f"[Thresholds] {run_dir / 'thresholds.json'}")
    print(f"[Thresholds] latest: {latest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fr", action="store_true",
                        help="finalize rewards at the next accepted request using evaluation_fr")
    main(fr=parser.parse_args().fr)
