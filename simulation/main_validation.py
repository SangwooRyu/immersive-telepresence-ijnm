"""Compare saved DQN policies on identical validation episodes.

Run from the project root: conda run -n vv-sim python -m simulation.main_validation
Physical settings come from --config; each policy's DQN input settings come
from its saved default.yaml. FPS/E2E follow analyze_fidelity's window means;
PSNR is weighted by rendered sample count within each episode. The final
table reports equally weighted episode means and sample standard deviations.
"""

import argparse
from copy import deepcopy
import csv
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, stdev

import yaml

from common.config import DEFAULT_RUNTIME_CONFIG_PATH, load_personalization_config, load_yaml_config
from common.dqn import DqnModel, ObservationSpec
from simulation.bandwidth_trace import BandwidthTraceManager
from simulation.env import TelepresenceSimEnv
from simulation.evaluation import run_fixed_placement_episode
from simulation.profile_manager import ProfileManager
from simulation.validation import build_validation_scenarios, validate_validation_config


DEFAULT_POLICIES = (
    "drl-base", "drl-fps-l", "drl-fps-h", "drl-e2e-l", "drl-e2e-h",
    "drl-psnr-l", "drl-psnr-h",
)
DEFAULT_MODEL_ROOT = Path("runs/simulation/ijnm-rev")


def episode_metrics(result):
    """Use the same metric conventions as simulation.analysis.analyze_fidelity."""
    total = samples = 0.0
    for record in result["telemetry_records"]:
        for peer in record["telemetry"]["peer"].values():
            count = float(peer["psnr_sample_count"])
            total += float(peer["qc_psnr_avg"]) * count
            samples += count
    return {
        "fps": result["mean_rendering_fps"],
        "e2e_ms": result["mean_e2e_latency_ms"] if result["latency_sample_count"] else math.nan,
        "psnr": total / samples if samples else math.nan,
        "fps_samples": result["rendering_sample_count"],
        "e2e_samples": result["latency_sample_count"],
        "psnr_samples": int(samples),
    }


def evaluate_policies(cfg, model_root, policies, output, *, device="cpu"):
    """Evaluate final model.zip artifacts without training or selecting checkpoints."""
    cfg = deepcopy(cfg)
    cfg["network"]["trace_dir"] = str(validate_validation_config(cfg))
    # Check all inputs before starting potentially lengthy simulations.
    policy_configs = {}
    for policy in policies:
        directory = model_root / policy
        if not (directory / "model.zip").is_file():
            raise FileNotFoundError(f"Missing policy model: {directory / 'model.zip'}")
        policy_configs[policy] = load_yaml_config(directory / "default.yaml")["dqn"]
    scenarios = build_validation_scenarios(cfg, BandwidthTraceManager(cfg).trace_pool)
    num_clients = cfg["simulation"]["validation"].get("num_clients", 3)
    output.mkdir(parents=True, exist_ok=True)
    saved_config = {**cfg, "personalization": json.loads(json.dumps(asdict(cfg["personalization"]), default=str))}
    (output / "default.yaml").write_text(yaml.safe_dump(saved_config, sort_keys=False), encoding="utf-8")
    (output / "traces.json").write_text(json.dumps({
        "trace_dir": cfg["network"]["trace_dir"], "num_clients": num_clients,
        "num_trace": cfg["simulation"]["validation"]["num_trace"],
        "num_episodes": len(scenarios), "episodes": scenarios,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[Validation] {len(scenarios)} episodes, {num_clients} clients per episode; output={output}", flush=True)
    profiles = ProfileManager(cfg["simulation"]["profile"]["root"], cfg["simulation"]["max_num_clients"])
    summaries = []
    for policy in policies:
        policy_cfg = deepcopy(cfg)
        policy_cfg["dqn"] = deepcopy(policy_configs[policy])
        model_path = model_root / policy / "model.zip"
        model = DqnModel(
            ObservationSpec.from_dqn_config(policy_cfg["dqn"]), policy_cfg["dqn"],
            str(model_path), device=device,
        ).load()
        env = TelepresenceSimEnv(policy_cfg, profiles)
        directory = output / policy
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "dqn.yaml").write_text(yaml.safe_dump(policy_cfg["dqn"], sort_keys=False), encoding="utf-8")
        episodes = []
        try:
            with (directory / "episodes.jsonl").open("w", encoding="utf-8") as stream:
                for index, scenario in enumerate(scenarios, start=1):
                    env.reset(seed=scenario["seed"], options={
                        "num_clients": num_clients, "trace_names": scenario["client_traces"],
                    })
                    result = run_fixed_placement_episode(
                        env, "dqn-test", action_selector=lambda current_env, client_idx, request: model.predict(
                            current_env.get_client_observation(client_idx, request=request), deterministic=True,
                        ),
                    )
                    row = {
                        "episode": index, **scenario, "node_ids": list(env.active_node_ids),
                        "num_clients": env.active_num_clients,
                        "reward": result["reward"], "decisions": result["decisions"],
                        **episode_metrics(result),
                    }
                    if not row["fps_samples"] or not row["decisions"]:
                        raise ValueError(f"No validation telemetry/decisions for {policy}, episode {index}")
                    episodes.append(row)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    print(f"[Validation] {policy} episode={index}/{len(scenarios)} "
                          f"FPS={row['fps']:.2f} E2E={row['e2e_ms']:.2f}ms PSNR={row['psnr']:.2f}dB", flush=True)
        finally:
            env.close()
        summary = {"policy": policy, "model_path": str(model_path), "episodes": len(episodes)}
        for key in ("fps", "e2e_ms", "psnr"):
            values = [row[key] for row in episodes if math.isfinite(row[key])]
            summary[f"{key}_mean"] = mean(values) if values else math.nan
            summary[f"{key}_std"] = stdev(values) if len(values) > 1 else (0.0 if values else math.nan)
            summary[f"{key}_measured_episodes"] = len(values)
        summaries.append(summary)
        with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        del model
    return summaries


def print_summary(rows):
    print(f"\n{'policy':<14} {'episodes':>8} {'FPS mean±std':>18} {'E2E mean±std (ms)':>20} {'PSNR mean±std (dB)':>20}")
    for row in rows:
        cells = []
        for key in ("fps", "e2e_ms", "psnr"):
            count = row[f"{key}_measured_episodes"]
            cell = f"{row[f'{key}_mean']:.2f}±{row[f'{key}_std']:.2f}" if count else "N/A"
            if 0 < count < row["episodes"]:
                cell += f" ({count}/{row['episodes']})"
            cells.append(cell)
        print(f"{row['policy']:<14} {row['episodes']:>8} {cells[0]:>18} {cells[1]:>20} {cells[2]:>20}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_RUNTIME_CONFIG_PATH)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--policies", nargs="+", choices=DEFAULT_POLICIES, default=list(DEFAULT_POLICIES))
    parser.add_argument("--output", type=Path, help="result directory (default: <model-root>/validation_<timestamp>)")
    parser.add_argument("--device", default="cpu", help="model inference device (default: cpu)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-traces", type=int, help="distinct validation traces, divisible by client count")
    parser.add_argument("--num-clients", type=int)
    parser.add_argument("--intervals", type=int, help="override simulation.episode_length")
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    cfg["personalization"] = load_personalization_config()
    for argument, key in ((args.num_traces, "num_trace"), (args.num_clients, "num_clients")):
        if argument is not None:
            cfg["simulation"].setdefault("validation", {})[key] = argument
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.intervals is not None:
        cfg["simulation"]["episode_length"] = args.intervals
    # Standalone inference has no checkpoint cadence requirement.
    cfg["simulation"].setdefault("validation", {})["every_n_episode"] = 1
    output = args.output or args.model_root / datetime.now().strftime("validation_%Y%m%d_%H%M%S_%f")
    try:
        rows = evaluate_policies(cfg, args.model_root, args.policies, output, device=args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print_summary(rows)
    print(f"wrote {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
