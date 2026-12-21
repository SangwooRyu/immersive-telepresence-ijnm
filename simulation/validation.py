"""Select the final DQN checkpoint using a shared set of validation traces."""

from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from common.config import PROJECT_ROOT
from common.dqn import DqnModel, ObservationSpec

try:
    from .env import TelepresenceSimEnv
    from .evaluation import run_fixed_placement_episode
except ImportError:
    from env import TelepresenceSimEnv
    from evaluation import run_fixed_placement_episode


def validate_validation_config(cfg):
    """Check settings and trace availability before starting a long training run."""
    simulation_cfg = cfg["simulation"]
    validation_cfg = simulation_cfg.get("validation", {})
    for key in ("every_n_episode", "num_trace"):
        value = validation_cfg.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"simulation.validation.{key} must be a positive integer")
    num_clients = validation_cfg.get("num_clients", 3)
    if (
        isinstance(num_clients, bool) or not isinstance(num_clients, int)
        or not 2 <= num_clients <= simulation_cfg["max_num_clients"]
    ):
        raise ValueError("simulation.validation.num_clients must be an integer between 2 and simulation.max_num_clients")
    if validation_cfg["num_trace"] % num_clients:
        raise ValueError("simulation.validation.num_trace must be divisible by simulation.validation.num_clients")
    configured_dir = cfg["network"]["trace_dir"]
    if not configured_dir:
        raise ValueError("Validation requires network.trace_dir with a validation split")
    trace_root = Path(configured_dir)
    if not trace_root.is_absolute():
        trace_root = PROJECT_ROOT / trace_root
    if trace_root.name in {"train", "test", "validation"}:
        trace_root = trace_root.parent
    trace_dir = trace_root / "validation"
    count = sum(path.is_file() for path in trace_dir.rglob("*"))
    if count < validation_cfg["num_trace"]:
        raise ValueError(
            f"Validation requires {validation_cfg['num_trace']} distinct traces, "
            f"but found {count} in {trace_dir}"
        )
    duration_ms = simulation_cfg["episode_length"] * simulation_cfg["timestep_ms"]
    first_reward_ms = 1000 * max(
        cfg["telemetry"]["client_telemetry_interval_sec"],
        cfg["placement"]["request"]["interval_sec"],
    )
    if duration_ms <= first_reward_ms:
        raise ValueError("Validation episodes must exceed the telemetry and placement request intervals")
    return trace_dir


def build_validation_scenarios(cfg, trace_pool):
    """Choose ordered episode/client traces once with an independent RNG."""
    num_clients = cfg["simulation"]["validation"].get("num_clients", 3)
    indices = np.random.default_rng(cfg["seed"]).choice(
        len(trace_pool), size=cfg["simulation"]["validation"]["num_trace"], replace=False,
    )
    traces = [trace_pool[int(index)] for index in indices]
    return [
        {
            "seed": int(cfg["seed"]) + offset // num_clients,
            "client_traces": [trace["name"] for trace in traces[offset:offset + num_clients]],
        }
        for offset in range(0, len(traces), num_clients)
    ]


def select_best_checkpoint(cfg, profile_manager, checkpoints, run_dir, *, fr=False):
    """Evaluate every checkpoint on shared per-client trace groups.

    Distinct traces are grouped into episodes with a fixed client count and one
    trace per client. Seeds, hardware and QoE assignments repeat for every model.
    The score is the mean of the episodes' mean delayed decision rewards, using
    the same reward definition as training. Equal scores keep the earlier model.
    """
    evaluate_episode = run_fixed_placement_episode
    if fr:
        try:
            from .evaluation_fr import run_fixed_placement_episode as evaluate_episode
        except ImportError:
            from evaluation_fr import run_fixed_placement_episode as evaluate_episode
    trace_dir = validate_validation_config(cfg)
    checkpoints = [Path(path) for path in checkpoints]
    if not checkpoints:
        raise ValueError("Validation requires at least one saved checkpoint")
    validation_cfg = deepcopy(cfg)
    validation_cfg["network"]["trace_dir"] = str(trace_dir)
    num_clients = cfg["simulation"]["validation"].get("num_clients", 3)
    env = TelepresenceSimEnv(validation_cfg, profile_manager)
    output = Path(run_dir) / "validation"
    output.mkdir(parents=True, exist_ok=True)
    try:
        # Choose once, before loading or evaluating any checkpoint. Using an
        # independent RNG keeps the choice independent of the training duration.
        scenarios = build_validation_scenarios(cfg, env.bandwidth_trace.trace_pool)
        num_trace = sum(len(scenario["client_traces"]) for scenario in scenarios)
        (output / "traces.json").write_text(
            json.dumps({
                "trace_dir": str(trace_dir), "num_clients": num_clients,
                "num_trace": num_trace, "num_episodes": len(scenarios), "episodes": scenarios,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[Validation] {len(scenarios)} episodes, {num_clients} clients per episode, {num_trace} distinct traces", flush=True)
        for index, scenario in enumerate(scenarios, start=1):
            assignments = ", ".join(
                f"client-{client_idx}={name}" for client_idx, name in enumerate(scenario["client_traces"])
            )
            print(f"[Validation] episode={index} seed={scenario['seed']} {assignments}", flush=True)
        best_path = None
        best_score = -math.inf
        scores = []
        with (output / "rewards.jsonl").open("w", encoding="utf-8") as stream:
            for checkpoint in checkpoints:
                model = DqnModel(
                    ObservationSpec.from_dqn_config(cfg["dqn"]), cfg["dqn"],
                    str(checkpoint), device=cfg["dqn"].get("device_simul", "auto"),
                ).load()

                def select_action(current_env, client_idx, request):
                    observation = current_env.get_client_observation(client_idx, request=request)
                    return model.predict(observation, deterministic=True)

                episodes = []
                for scenario in scenarios:
                    # Apply the exact ordered client assignments before node
                    # setup and initial bandwidth sampling; never resample them.
                    env.reset(seed=scenario["seed"], options={
                        "num_clients": num_clients,
                        "trace_names": scenario["client_traces"],
                    })
                    result = evaluate_episode(
                        env, "dqn-test", action_selector=select_action, collect_telemetry=False,
                    )
                    if not math.isfinite(result["reward"]) or not result["decisions"]:
                        raise ValueError(f"Invalid validation reward for {checkpoint.name}: {scenario['client_traces']}")
                    episodes.append({
                        **scenario,
                        "node_ids": list(env.active_node_ids),
                        "num_clients": env.active_num_clients,
                        "client_traces": list(env.bandwidth_trace.selected_trace_names),
                        "reward": result["reward"],
                        "interval_reward": result["interval_reward"],
                        "decisions": result["decisions"],
                    })
                score = mean(row["reward"] for row in episodes)
                row = {
                    "checkpoint": str(checkpoint.relative_to(run_dir)),
                    "mean_reward": score,
                    "episodes": episodes,
                }
                scores.append({"checkpoint": row["checkpoint"], "mean_reward": score})
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"[Validation] {checkpoint.name} mean_reward={score:.6f}", flush=True)
                if score > best_score:
                    best_path, best_score = checkpoint, score
                del model
        summary = {
            "fr": fr,
            "reward_metric": (
                "mean of per-episode mean fixed-request decision rewards" if fr
                else "mean of per-episode mean delayed decision rewards"
            ),
            "num_clients": num_clients,
            "num_trace": num_trace,
            "num_episodes": len(scenarios),
            "best_checkpoint": str(best_path.relative_to(run_dir)),
            "best_mean_reward": best_score,
            "checkpoints": scores,
            "episodes": scenarios,
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8",
        )
        print(f"[Validation] best={best_path.name} mean_reward={best_score:.6f}", flush=True)
        return best_path
    finally:
        env.close()
