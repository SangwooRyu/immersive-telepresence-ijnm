"""Shared episode evaluation and telemetry for simulator analysis tools."""

from collections import Counter

import numpy as np

from common.mixed_policy import resolve_fixed_placements


def force_placement(client, mode):
    if mode == "current":
        return
    placements = {
        "self": client.placement.self_loop,
        "peer": client.placement.peer_loop,
        "personalization": client.placement.personalization,
    }
    fixed_edge_type = {
        "self-edge": "self",
        "peer-edge": "peer",
        "pers-edge": "personalization",
    }.get(mode)
    if mode not in {"all-edge", "all-local"} and fixed_edge_type is None:
        raise ValueError(f"unknown placement mode: {mode}")
    for request_type, placement in placements.items():
        local_tasks, edge_tasks = placement
        if request_type == "peer":
            if mode == "all-edge" or request_type == fixed_edge_type:
                edge_tasks[:] = local_tasks
            elif mode == "all-local":
                edge_tasks.clear()
            continue
        if mode == "all-edge" or request_type == fixed_edge_type:
            edge_tasks.extend(local_tasks)
            local_tasks.clear()
        elif mode == "all-local":
            local_tasks.extend(edge_tasks)
            edge_tasks.clear()
        elif fixed_edge_type is not None:
            continue
        else:
            raise ValueError(f"unknown placement mode: {mode}")


def validate_fixed_placement(client, mode):
    """Raise if a fixed-policy session has drifted from its target placement."""
    expected_edge_type = {
        "self-edge": "self",
        "peer-edge": "peer",
        "pers-edge": "personalization",
    }.get(mode)
    if mode not in {"all-edge", "all-local"} and expected_edge_type is None:
        raise ValueError(f"unknown fixed placement mode: {mode}")

    pipelines = {
        "self": tuple(client.self_pipeline),
        "peer": tuple(client._expected_peer_ids),
        "personalization": tuple(client.personalization_task),
    }
    for request_type, (local_tasks, edge_tasks) in client.get_placement().items():
        should_be_edge = mode == "all-edge" or request_type == expected_edge_type
        if request_type == "peer":
            expected_local = pipelines[request_type]
            expected_edge = pipelines[request_type] if should_be_edge else tuple()
        else:
            expected_local = tuple() if should_be_edge else pipelines[request_type]
            expected_edge = pipelines[request_type] if should_be_edge else tuple()
        actual_local = tuple(local_tasks)
        actual_edge = tuple(edge_tasks)
        if actual_local != expected_local or actual_edge != expected_edge:
            raise RuntimeError(
                "fixed placement drifted: "
                f"policy={mode} client={client.client_id} request_type={request_type} "
                f"expected_local={list(expected_local)} expected_edge={list(expected_edge)} "
                f"actual_local={list(actual_local)} actual_edge={list(actual_edge)}"
            )


def _util_percent(ratio):
    """Export utilization with the same 0..100% convention as emulation."""
    return min(max(float(ratio) * 100.0, 0.0), 100.0)


def run_fixed_placement_episode(env, placement_mode, intervals=None, action_selector=None,
                                collect_telemetry=True):
    """Evaluate placement or a dynamic policy with delayed and per-time rewards.

    Disable collect_telemetry during optimization to skip detailed export records.
    """
    cfg = env.cfg
    simulation_cfg = cfg["simulation"]
    reward_cfg = cfg["dqn"]["reward"]
    total_intervals = intervals or int(simulation_cfg["episode_length"])
    fixed_placements = resolve_fixed_placements(
        placement_mode, (client.client_id for client in env.clients),
    )
    pending = {}
    reward_sum = 0.0
    reward_count = 0
    outcome_count = 0
    interval_reward_sum = 0.0
    telemetry_count = 0
    interval_component_sums = {
        "received_qoe": 0.0,
        "provided_qoe": 0.0,
        "resource_penalty": 0.0,
    }
    component_sums = {
        "received_qoe": 0.0,
        "provided_qoe": 0.0,
        "resource_violation": 0.0,
    }
    action_counts = Counter()
    fps_samples = []
    e2e_samples = []
    telemetry_records = []
    previous_self_counts = [
        {"generated": 0, "completed": 0, "dropped": 0}
        for _ in env.clients
    ]
    if fixed_placements:
        for client in env.clients:
            validate_fixed_placement(client, fixed_placements[str(client.client_id)])

    def finalize(client_idx, sample):
        nonlocal reward_sum, reward_count, outcome_count
        reward = env.compute_client_reward(
            client_idx=client_idx,
            decision=sample,
            next_obs=env.get_client_observation(client_idx),
        )
        reward_sum += float(reward)
        reward_count += 1
        for outcome in sample["outcomes"]:
            outcome_count += 1
            component_sums["received_qoe"] += (
                reward_cfg["w_received_qoe"] * outcome["received_qoe"]
            )
            component_sums["provided_qoe"] += (
                reward_cfg["w_provided_qoe"] * outcome["provided_qoe"]
            )
            component_sums["resource_violation"] -= (
                reward_cfg["w_resource_violation"]
                * outcome["resource_violation"]
            )

    for _ in range(total_intervals):
        while env.has_pending_requests:
            request = env.pop_request()
            client_idx = int(request["client_idx"])
            samples = pending.get(client_idx, [])
            previous_sample = samples[-1] if samples else None
            if previous_sample is not None:
                elapsed_steps = (
                    env.sim_step - int(previous_sample["decision_sim_step"])
                )
                if elapsed_steps < max(
                    1,
                    round(
                        float(cfg["placement"]["request"]["interval_sec"])
                        * 1000.0
                        / float(simulation_cfg["timestep_ms"])
                    ),
                ):
                    continue
            remaining = []
            for sample in samples:
                if env.edge.sim_time_ms >= sample["reward_ready_at_ms"]:
                    finalize(client_idx, sample)
                else:
                    remaining.append(sample)
            pending[client_idx] = remaining
            action = (
                13
                if action_selector is None
                else int(action_selector(env, client_idx, request))
            )
            action_counts[action] += 1
            observation = env.get_client_observation(client_idx, request=request)
            result = env.apply_action(action, client_idx=client_idx)
            reward_ready_at_ms = env.edge.sim_time_ms
            if "cooldown_started" in result["lock_status"].values():
                reward_ready_at_ms += max(float(cfg["placement"]["cooldown_sec"]), 0.0) * 1000.0
            remaining.append({
                "action": action,
                "decision_sim_step": env.sim_step,
                "observation": observation,
                "reward_ready_at_ms": reward_ready_at_ms,
                "outcomes": [],
            })
            if fixed_placements:
                client = env.clients[client_idx]
                validate_fixed_placement(client, fixed_placements[str(client.client_id)])
        _, outcomes, _, _, info = env.advance_physical_interval()
        if fixed_placements:
            for client in env.clients:
                validate_fixed_placement(client, fixed_placements[str(client.client_id)])
        if collect_telemetry and info.get("telemetry_recorded"):
            window_sec = float(cfg["telemetry"]["client_telemetry_interval_sec"])
            throughput = dict(info.get("throughput", {}))
            edge_timing = dict(info.get("edge_timing", {}))
            workload = dict(info.get("workload", {}))
            for client_idx, performance in enumerate(info.get("performance", [])):
                fps_samples.extend(float(value) for value in performance["peer_fps"].values())
                e2e_samples.extend(
                    float(value)
                    for value in performance["peer_e2e_latency_ms"].values()
                    if float(value) > 0.0
                )
                client = env.clients[client_idx]
                peer_stage_timing = client.peer_stage_timing(reset=True)
                state = client.self_loop_state
                generated = int(state.generated)
                completed = int(state.processed)
                dropped = int(state.dropped)
                previous = previous_self_counts[client_idx]
                self_generated_window = generated - previous["generated"]
                self_completed_window = completed - previous["completed"]
                self_dropped_window = dropped - previous["dropped"]
                previous_self_counts[client_idx] = {
                    "generated": generated,
                    "completed": completed,
                    "dropped": dropped,
                }
                peer = {}
                for peer_id, peer_fps in performance["peer_fps"].items():
                    peer_id = str(peer_id)
                    peer[peer_id] = {
                        "rendering_fps": float(peer_fps),
                        "rendering_sample_count": int(
                            performance["peer_rendering_sample_count"].get(int(peer_id), 0)
                        ),
                        "e2e_avg_ms": float(
                            max(
                                performance["peer_e2e_latency_ms"].get(int(peer_id), 0.0),
                                0.0,
                            )
                        ),
                        "latency_sample_count": int(
                            performance["peer_latency_sample_count"].get(int(peer_id), 0)
                            if performance["peer_e2e_latency_ms"].get(int(peer_id), 0.0) > 0.0
                            else 0
                        ),
                        "qc_psnr_avg": float(performance["peer_psnr"].get(int(peer_id), 0.0)),
                        "psnr_sample_count": int(
                            performance["peer_psnr_sample_count"].get(int(peer_id), 0)
                        ),
                    }
                edge_by_lane = dict(edge_timing.get("by_lane", {}))
                self_stage = dict(edge_by_lane.get("self", {}))
                peer_stage = dict(edge_by_lane.get("peer", {}))
                telemetry_records.append({
                    "client_id": str(client_idx),
                    "timestamp_ms": float(env.sim_step * simulation_cfg["timestep_ms"]),
                    "telemetry": {
                        "timestamp_ms": float(env.sim_step * simulation_cfg["timestep_ms"]),
                        "window_sec": window_sec,
                        "resources": {
                            "cpu_util": _util_percent(client.resources.cpu_ratio),
                            "gpu_util": _util_percent(client.resources.gpu_ratio),
                            "memory_util": _util_percent(client.resources.ram_ratio),
                            "ram_used_mb": float(client.resources.current_ram_mb),
                            "ram_total_mb": float(client.capacity.ram_mb),
                            "vram_util": _util_percent(client.resources.vram_ratio),
                            "vram_used_mb": float(client.resources.current_vram_mb),
                            "vram_total_mb": float(client.capacity.vram_mb),
                            "gpu_available": True,
                        },
                        "edge_resources": {
                            "cpu_util": _util_percent(env.edge.resources.cpu_ratio),
                            "gpu_util": _util_percent(env.edge.resources.gpu_ratio),
                            "memory_util": _util_percent(env.edge.resources.ram_ratio),
                            "ram_used_mb": float(env.edge.resources.current_ram_mb),
                            "ram_total_mb": float(env.edge.capacity.ram_mb),
                            "vram_util": _util_percent(env.edge.resources.vram_ratio),
                            "vram_used_mb": float(env.edge.resources.current_vram_mb),
                            "vram_total_mb": float(env.edge.capacity.vram_mb),
                            "gpu_available": True,
                        },
                        "network": {
                            "downlink_mbps": float(
                                throughput.get("downlink_mbps", {}).get(client_idx, 0.0)
                            ),
                            "downlink_window_bytes": float(
                                throughput.get("downlink_mbps", {}).get(client_idx, 0.0)
                                * window_sec
                                * 1_000_000.0
                                / 8.0
                            ),
                        },
                        "self": {
                            "generated": float(self_generated_window),
                            "fps": float(performance["self_fps"]),
                            "drop_fps": self_dropped_window / max(window_sec, 1e-6),
                            "completed": float(self_completed_window),
                            "dropped": float(self_dropped_window),
                            "total_completed": float(completed),
                            "total_dropped": float(dropped),
                        },
                        "peer": peer,
                        "personalization": {
                            "iteration": float(client.personalization_loop_state.iteration),
                        },
                        "throughput": throughput,
                        "edge_timing": edge_timing,
                        # Additive comparison view. The original telemetry
                        # fields above remain the source of truth.
                        "fidelity": {
                            "self_stage_queue_ms": float(
                                self_stage.get("queue_ms_mean", 0.0)
                            ),
                            "self_stage_compute_ms": float(
                                self_stage.get("compute_ms_mean", 0.0)
                            ),
                            "self_stage_processed_frames": float(
                                self_completed_window
                            ),
                            "peer_stage_queue_ms": float(
                                peer_stage_timing["queue_ms"]
                            ),
                            "peer_stage_compute_ms": float(
                                peer_stage_timing["compute_ms"]
                            ),
                            "peer_input_received_frames": float(
                                peer_stage_timing["received"]
                            ),
                            "peer_input_dropped_frames": float(
                                peer_stage_timing["dropped"]
                            ),
                            "peer_stage_processed_frames": float(
                                peer_stage_timing["processed"]
                            ),
                            "client_to_edge_transfer_ms": 0.0,
                            "edge_to_client_transfer_ms": 0.0,
                            "self_queue_drop_count": float(
                                self_dropped_window
                            ),
                            "peer_queue_drop_count": float(
                                peer_stage_timing["dropped"]
                            ),
                            "client_gpu_util": _util_percent(
                                client.resources.gpu_ratio
                            ),
                            "edge_gpu_util": _util_percent(
                                env.edge.resources.gpu_ratio
                            ),
                        },
                        "workload": workload,
                        "drops": {
                            "self": {"window": float(self_dropped_window), "total": float(dropped)},
                            "edge": {
                                "coalesced_tasks": float(env.edge.coalesced_tasks),
                                "coalesced_peer_deliveries": float(env.edge.coalesced_delivery_tasks),
                                "coalesced_task_self": float(
                                    env.edge.coalesced_tasks_by_lane.get("self", 0)
                                ),
                                "coalesced_task_peer": float(
                                    env.edge.coalesced_tasks_by_lane.get("peer", 0)
                                ),
                                "coalesced_task_personalization": float(
                                    env.edge.coalesced_tasks_by_lane.get("personalization", 0)
                                ),
                                "coalesced_delivery_peer": float(
                                    env.edge.coalesced_delivery_by_lane.get("peer", 0)
                                ),
                            },
                        },
                        "placement": {
                            request_type: {
                                "local_tasks": list(placement[0]),
                                "edge_tasks": list(placement[1]),
                            }
                            for request_type, placement in client.get_placement().items()
                        },
                    },
                })
        if not info["telemetry_recorded"]:
            continue
        telemetry_count += 1
        if outcomes:
            interval_rewards = []
            for outcome in outcomes:
                received = reward_cfg["w_received_qoe"] * float(
                    outcome["received_qoe"]
                )
                provided = reward_cfg["w_provided_qoe"] * float(
                    outcome["provided_qoe"]
                )
                penalty = -reward_cfg["w_resource_violation"] * float(
                    outcome["resource_violation"]
                )
                interval_component_sums["received_qoe"] += received
                interval_component_sums["provided_qoe"] += provided
                interval_component_sums["resource_penalty"] += penalty
                interval_rewards.append(received + provided)
            interval_reward_sum += float(np.mean(interval_rewards))
        for client_idx, samples in pending.items():
            if client_idx < len(outcomes):
                for sample in samples:
                    sample["outcomes"].append(outcomes[client_idx])

    for client_idx, samples in pending.items():
        for sample in samples:
            finalize(client_idx, sample)

    count = max(reward_count, 1)
    component_count = max(outcome_count, 1)
    return {
        "placement": placement_mode,
        "reward": reward_sum / count,
        "received_qoe": component_sums["received_qoe"] / component_count,
        "provided_qoe": component_sums["provided_qoe"] / component_count,
        "resource_penalty": component_sums["resource_violation"] / component_count,
        "interval_reward": interval_reward_sum / max(telemetry_count, 1),
        "interval_received_qoe": interval_component_sums["received_qoe"]
        / max(telemetry_count * max(len(env.clients), 1), 1),
        "interval_provided_qoe": interval_component_sums["provided_qoe"]
        / max(telemetry_count * max(len(env.clients), 1), 1),
        "interval_resource_penalty": interval_component_sums["resource_penalty"]
        / max(telemetry_count * max(len(env.clients), 1), 1),
        "decisions": reward_count,
        "action_counts": action_counts,
        "mean_rendering_fps": float(np.mean(fps_samples)) if fps_samples else 0.0,
        "mean_e2e_latency_ms": float(np.mean(e2e_samples)) if e2e_samples else 0.0,
        "rendering_sample_count": len(fps_samples),
        "latency_sample_count": len(e2e_samples),
        "telemetry_records": telemetry_records,
    }
