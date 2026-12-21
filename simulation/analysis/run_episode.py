"""Evaluate one or more policies over repeated simulation episodes."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, stdev

import yaml

from common.config import DEFAULT_RUNTIME_CONFIG_PATH, load_personalization_config, load_yaml_config
from common.dqn import DqnModel, ObservationSpec
from common.mixed_policy import FIXED_POLICIES, resolve_fixed_placements
from common.rule import RulePolicy
from emulation.analysis.analyze_policy import summarize
from emulation.analysis.analyze_runs import format_value, print_table, write_csv
from emulation.analysis.metrics import METRICS, analyze
from simulation.env import TelepresenceSimEnv
from simulation.evaluation import force_placement, run_fixed_placement_episode
from simulation.profile_manager import ProfileManager
from simulation.bandwidth_trace import configure_stable_bandwidth


POLICIES = (*FIXED_POLICIES, "fixed", "dqn-test", "drl", "rule")
DEFAULT_POLICIES = (*FIXED_POLICIES, "fixed", "dqn-test", "rule")
REWARD_METRICS = (
    ("interval_reward", "Reward", False),
    ("interval_received_qoe", "Received QoE", False),
    ("interval_provided_qoe", "Provided QoE", False),
    ("interval_resource_penalty", "Resource penalty", False),
)


def load_config(path: Path) -> dict:
    config = load_yaml_config(path)
    config["personalization"] = load_personalization_config()
    return config


def run_episode(config: dict, policy: str, seed: int, intervals: int, num_clients: int,
                node_ids: list[int] | None, model: DqnModel | RulePolicy | None, output: Path,
                *, fr: bool = False) -> dict:
    """Use the same seeded environment setup for every compared policy."""
    evaluate_episode = run_fixed_placement_episode
    if fr:
        from simulation.evaluation_fr import run_fixed_placement_episode as evaluate_episode
    env = TelepresenceSimEnv(
        deepcopy(config),
        ProfileManager(config["simulation"]["profile"]["root"], config["simulation"]["max_num_clients"]),
    )
    options = {"num_clients": num_clients}
    if node_ids is not None:
        options["node_ids"] = node_ids
    env.reset(seed=seed, options=options)
    fixed_placements = resolve_fixed_placements(policy, range(num_clients))
    if fixed_placements:
        for client in env.clients:
            force_placement(client, fixed_placements[str(client.client_id)])

    def select_action(current_env, client_idx, request):
        if policy == "fixed":
            return config["runtime"]["edge_policy"]["fixed_action"]
        assert model is not None
        return model.predict(current_env.get_client_observation(client_idx, request), deterministic=True)

    result = evaluate_episode(
        env, policy, intervals=intervals,
        action_selector=None if fixed_placements else select_action,
    )
    output.mkdir(parents=True, exist_ok=False)
    metrics_path = output / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as stream:
        for record in result["telemetry_records"]:
            # Keep the simulator's original fields for existing analysis tools,
            # and add the current emulation metric schema for identical weighting.
            telemetry = record["telemetry"]
            telemetry["peer_quality"] = {
                peer_id: {
                    "rendering_fps": peer["rendering_fps"],
                    "rendered_count": peer["rendering_sample_count"],
                    "e2e_avg_ms": peer["e2e_avg_ms"],
                    "e2e_count": peer["latency_sample_count"],
                    "psnr_avg": peer["qc_psnr_avg"],
                    "psnr_count": peer["psnr_sample_count"],
                }
                for peer_id, peer in telemetry["peer"].items()
            }
            stream.write(json.dumps(record) + "\n")
    metrics, _, _ = analyze(metrics_path)
    row = {
        "fr": fr,
        "policy": policy, "seed": seed, "node_ids": list(env.active_node_ids),
        **metrics,
        **{key: result[key] for key in (
            "reward", "received_qoe", "provided_qoe", "resource_penalty",
            "interval_reward", "interval_received_qoe", "interval_provided_qoe",
            "interval_resource_penalty", "decisions",
        )},
    }
    (output / "summary.json").write_text(
        json.dumps({**row, "action_counts": result["action_counts"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[{policy}] {output.name} seed={seed} FPS={row['mean_rendering_fps']:.2f} "
          f"E2E={row['mean_e2e_latency_ms']:.2f}ms actions={dict(result['action_counts'])}", flush=True)
    return row


def print_summary(rows: list[dict], metrics: tuple) -> None:
    cells = []
    for row in rows:
        values = [row["policy"], str(row["runs"])]
        for key, _, percentage in metrics:
            value, std = row[f"{key}_mean"], row[f"{key}_std"]
            values.append("N/A" if not math.isfinite(value) else
                          f"{format_value(value, percentage)}±{format_value(std, percentage)}")
        cells.append(values)
    print_table(["policy", "runs", *[label for _, label, _ in metrics]], cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_RUNTIME_CONFIG_PATH)
    parser.add_argument("--policies", "--policy", nargs="+", metavar="POLICY",
                        help="supports fixed placements, mixed-N, fixed, dqn-test/drl, rule")
    parser.add_argument("--episodes", "--repeats", type=int, default=3)
    parser.add_argument("--model", help="default: runtime.edge_policy.model_path from YAML")
    parser.add_argument("--thresholds", help="rule JSON (default: runtime.edge_policy.threshold_path)")
    parser.add_argument("--stable-network", action="store_true",
                        help="disable traces and noise; use fixed 1000 Mbps client links")
    parser.add_argument("--seed", type=int, help="fixed seed for every episode (default: YAML seed)")
    parser.add_argument("--intervals", type=int, help="default: simulation.episode_length")
    parser.add_argument("--num-clients", type=int, help="default: simulation.max_num_clients")
    parser.add_argument("--node-ids", type=int, nargs="+", help="fix the client hardware profiles")
    parser.add_argument("--output", type=Path, help="new output directory (default: simulation.output_root/evaluation/<timestamp>)")
    parser.add_argument("--fr", action="store_true",
                        help="finalize rewards at the next accepted request using evaluation_fr")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stable_network:
        configure_stable_bandwidth(config)
    policies = args.policies or list(DEFAULT_POLICIES)
    if any(policy not in POLICIES and not policy.startswith("mixed-") for policy in policies):
        parser.error(f"supported policies: {', '.join(POLICIES)}, mixed-N")
    policies = list(dict.fromkeys(policies))
    intervals = args.intervals if args.intervals is not None else int(config["simulation"]["episode_length"])
    num_clients = args.num_clients if args.num_clients is not None else int(config["simulation"]["max_num_clients"])
    seed = args.seed if args.seed is not None else int(config["seed"])
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if intervals * float(config["simulation"]["timestep_ms"]) <= float(config["telemetry"]["client_telemetry_interval_sec"]) * 1000:
        parser.error("episode must be longer than one telemetry interval")
    if not 2 <= num_clients <= int(config["simulation"]["max_num_clients"]):
        parser.error("--num-clients must be between 2 and simulation.max_num_clients")
    try:
        for policy in policies:
            resolve_fixed_placements(policy, range(num_clients))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.node_ids is not None and (
        len(args.node_ids) != num_clients or len(set(args.node_ids)) != num_clients
        or any(node < 1 or node > int(config["simulation"]["max_num_clients"]) for node in args.node_ids)
    ):
        parser.error("--node-ids must contain one unique, valid profile ID per client")
    model = None
    if any(policy in ("dqn-test", "drl") for policy in policies):
        model_path = args.model or config["runtime"]["edge_policy"]["model_path"]
        try:
            model = DqnModel(
                ObservationSpec.from_dqn_config(config["dqn"]), config["dqn"], model_path,
                device=config["dqn"].get("device_simul", "auto"),
            ).load()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        config["runtime"]["edge_policy"]["model_path"] = model_path
    rule = None
    if "rule" in policies:
        threshold_path = args.thresholds or config["runtime"]["edge_policy"].get("threshold_path", "")
        try:
            rule = RulePolicy(ObservationSpec.from_dqn_config(config["dqn"]),
                              threshold_path=threshold_path).load()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        config["runtime"]["edge_policy"]["threshold_path"] = threshold_path
    if "fixed" in policies and not 0 <= config["runtime"]["edge_policy"]["fixed_action"] < 27:
        parser.error("runtime.edge_policy.fixed_action must be between 0 and 26")
    output = args.output or Path(config["simulation"]["output_root"]) / "evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    saved_config = {**config, "personalization": json.loads(json.dumps(asdict(config["personalization"]), default=str))}
    (output / "default.yaml").write_text(yaml.safe_dump(saved_config, sort_keys=False), encoding="utf-8")
    (output / "evaluation.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")
    runs = []
    for policy in policies:
        for episode in range(args.episodes):
            runs.append(run_episode(
                config, policy, seed,
                intervals, num_clients, args.node_ids, rule if policy == "rule" else model,
                output / policy / f"episode-{episode + 1:03d}",
                fr=args.fr,
            ))
    rows = summarize(runs, policies)
    # QoE columns use per-time averages so decision frequency does not change their weighting.
    for row in rows:
        for key, _, _ in REWARD_METRICS:
            values = [run[key] for run in runs if run["policy"] == row["policy"]]
            row[f"{key}_mean"] = mean(values)
            row[f"{key}_std"] = stdev(values) if len(values) > 1 else 0.0
    write_csv(output / "run_summary.csv", runs)
    write_csv(output / "policy_summary.csv", rows)
    print_summary(rows, METRICS)
    print_summary(rows, REWARD_METRICS)
    print(f"wrote results to {output}")


if __name__ == "__main__":
    main()
