"""Measure model-free GPU contention with the emulation's real workers.

Unlike :mod:`emulation.profiling.runner`, this starts a set of runtime workers
and submits one task to every worker together.  It stores measurements only;
it neither fits a contention formula nor chooses a simulation lookup policy.

Client mode uses its four dedicated lanes, so repeated tasks are invalid.
For every concurrency level, each task is profiled once as the target while
the remaining workers are filled by a rotated, balanced task sequence. Edge
uses a distinct synthetic participant per worker, matching its
participant-scoped worker registry.
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import time
from pathlib import Path
from typing import Any

from common.config import DEFAULT_RUNTIME_CONFIG_PATH, load_task_config, load_yaml_config
from emulation.client.workers import QueueWorker, create_queue, start_queue_worker
from emulation.profiling import runner


PROFILE_ROOT = Path(__file__).resolve().parent
TASKS = runner.TASKS
EDGE_WORKER_SPECS = {
    "landmark": ("emulation.edge.tasks:run_self_task", "emulation.edge.tasks:preload_self_pipeline"),
    "motion": ("emulation.edge.tasks:run_self_task", "emulation.edge.tasks:preload_self_pipeline"),
    "rendering": ("emulation.edge.tasks:run_peer_task", "emulation.edge.tasks:preload_peer_pipeline"),
    "personalization": ("emulation.edge.tasks:run_personalization_task", "emulation.edge.tasks:preload_personalization_pipeline"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("client", "edge"), default="client")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--concurrency", default=None,
                        help="comma-separated levels (default: 1 through --max-concurrency)")
    parser.add_argument("--max-concurrency", type=int, default=None,
                        help="default maximum; client is capped by its selected lanes")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--avatar-id", default="id1")
    parser.add_argument("--data-root", type=Path, default=PROFILE_ROOT / "data")
    parser.add_argument("--frame", type=Path, default=None)
    parser.add_argument("--default-config", type=Path, default=DEFAULT_RUNTIME_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=PROFILE_ROOT / "result" / "result_contention.json")
    return parser.parse_args()


def _parse_tasks(value: str) -> list[str]:
    tasks = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(tasks) - set(TASKS))
    if not tasks or unknown or len(tasks) != len(set(tasks)):
        raise ValueError(f"--tasks must contain only {TASKS}; unknown={unknown}")
    return tasks


def _parse_levels(value: str | None, maximum: int | None) -> list[int]:
    if value is None:
        assert maximum is not None
        return list(range(1, maximum + 1))
    levels = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not levels or levels[0] < 1 or (maximum is not None and levels[-1] > maximum):
        suffix = "positive integers" if maximum is None else f"between 1 and {maximum}"
        raise ValueError(f"--concurrency must contain {suffix}")
    return levels


def _scenarios(tasks: list[str], levels: list[int]) -> list[tuple[str, ...]]:
    """Build one balanced, target-centered scenario per task and level.

    We do not model task-composition effects in simulation, so enumerating all
    combinations would add cost without producing a distinct lookup key.  The
    cyclic rotation gives every task a turn as target and avoids always making
    the earliest tasks the background work.  In client mode ``level`` cannot
    exceed ``len(tasks)``, so every selected lane remains unique.  Edge levels
    may exceed it and then intentionally reuse task types on other synthetic
    participants.
    """
    scenarios = []
    for level in levels:
        for start in range(len(tasks)):
            workers = tuple(tasks[(start + offset) % len(tasks)] for offset in range(level))
            scenarios.append(workers)
    return scenarios


def _receive(result_queue: Any, expected: int, timeout_sec: float = 600.0) -> list[dict[str, Any]]:
    results = []
    deadline = time.monotonic() + timeout_sec
    while len(results) < expected:
        try:
            message = result_queue.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty as error:
            raise TimeoutError(f"timed out waiting for {expected} worker results; got {len(results)}") from error
        if not isinstance(message, dict):
            continue
        if not message.get("ok", False):
            raise RuntimeError(str(message.get("error", "worker task failed")))
        results.append(message)
    return results


def _start_worker(role: str, task_name: str, args: argparse.Namespace, result_queue: Any, slot_id: str, participant_id: str) -> QueueWorker:
    if role == "client":
        handler_path, preload_path = runner._WORKER_SPECS[task_name]
        preload_payload = {"data_root": str(args.data_root)} if task_name == "rendering" else ({"client_id": "profile-source"} if task_name == "personalization" else None)
    elif task_name == "personalization":
        # The real Edge executor enqueues training to a background thread, so
        # its worker-service timing only measures enqueue overhead. Use the
        # same synchronous adapter as the single-task profiler to measure the
        # actual GPU preparation and train_window work under contention.
        handler_path, preload_path = runner._WORKER_SPECS["personalization"]
        preload_payload = {"client_id": participant_id}
    else:
        handler_path, preload_path = EDGE_WORKER_SPECS[task_name]
        preload_payload = ({"client_id": participant_id} if task_name in {"landmark", "motion"}
                           else {"client_id": participant_id, "data_root": str(args.data_root)} if task_name == "rendering"
                           else None)
    maxsize = 0 if task_name == "rendering" else int(args.runtime_config["queues"]["maxsize"])
    return start_queue_worker(f"contention-{role}-{slot_id}", maxsize, result_queue, handler_path, preload_path, preload_payload)


def _client_task(task_name: str, source: dict[str, Any], motion_frame: dict[str, Any], motion: dict[str, Any], avatar_id: str) -> dict[str, Any]:
    task_args = argparse.Namespace(task=task_name, avatar_id=avatar_id)
    return runner._task(task_args, source if task_name == "landmark" else motion_frame, motion)


def _edge_task(task_name: str, source: dict[str, Any], motion_frame: dict[str, Any], motion: dict[str, Any], avatar_id: str, participant_id: str) -> dict[str, Any]:
    if task_name in {"landmark", "motion"}:
        task_frame = source if task_name == "landmark" else motion_frame
        frame = {"frame_idx": task_frame["frame_idx"], "payload": dict(task_frame["payload"]), "timestamps": {}}
        return {"pipeline_name": "self", "task_name": task_name, "edge_task_names": [task_name], "client_id": participant_id, "avatar_id": avatar_id, "session_id": "contention-profile", "frame": frame}
    if task_name == "rendering":
        return {"pipeline_name": "peer", "task_name": "rendering", "target_client_id": participant_id, "owner_client_id": participant_id, "rendering_client_id": "profile-source", "session_id": "contention-profile", "frame_idx": 0, "avatar_id": avatar_id, "motion": motion, "timestamps": {}, "save_debug_output": False}
    return {"pipeline_name": "personalization", "task_name": "update", "client_id": participant_id, "frame_idx": 0, "image_bytes": source["payload"]["image_bytes"], "motion": motion, "timestamps": {}}


def _initialize(role: str, worker: QueueWorker, task_name: str, task: dict[str, Any], result_queue: Any, avatar_state: bytes, participant_id: str) -> None:
    if task_name == "rendering":
        setup = ({"task_name": "avatar_load", "source_client_id": "profile-source", "avatar_state_bytes": avatar_state, "avatar_version": 1, "use_breakdown": True}
                 if role == "client" else {"pipeline_name": "peer", "task_name": "avatar_load", "target_client_id": participant_id, "owner_client_id": participant_id, "rendering_client_id": "profile-source", "avatar_id": "", "avatar_version": 1, "avatar_state_bytes": avatar_state, "avatar_load_request_id": "contention-profile", "use_breakdown": True})
        worker.submit(setup)
        _receive(result_queue, 1)
    warmups = int(load_task_config("personalization")["window_size"]) if task_name == "personalization" else 1
    for _ in range(warmups):
        worker.submit(task)
        _receive(result_queue, 1)


def _profile_combination(role: str, combination: tuple[str, ...], args: argparse.Namespace, prepared: tuple[dict[str, Any], dict[str, Any], dict[str, Any], bytes]) -> dict[str, Any]:
    source, motion_frame, motion, avatar_state = prepared
    result_queue = create_queue(int(args.runtime_config["queues"]["result_maxsize"]))
    slots: list[dict[str, Any]] = []
    try:
        for index, task_name in enumerate(combination):
            slot_id, participant_id = f"slot-{index}", f"contention-profile-{index}"
            worker = _start_worker(role, task_name, args, result_queue, slot_id, participant_id)
            task = (_client_task(task_name, source, motion_frame, motion, args.avatar_id) if role == "client" else _edge_task(task_name, source, motion_frame, motion, args.avatar_id, participant_id))
            slots.append({"slot_id": slot_id, "task": task_name, "participant_id": participant_id, "worker": worker, "payload": {**task, "use_breakdown": True, "contention_profile_slot": slot_id}})
        for slot in slots:
            _initialize(role, slot["worker"], slot["task"], slot["payload"], result_queue, avatar_state, slot["participant_id"])
        samples = {slot["slot_id"]: [] for slot in slots}
        for _ in range(args.iterations):
            for slot in slots:
                slot["worker"].submit(slot["payload"])
            for result in _receive(result_queue, len(slots)):
                task = result.get("task", {})
                slot_id = task.get("contention_profile_slot") if isinstance(task, dict) else None
                if slot_id not in samples:
                    raise RuntimeError(f"received an unrecognized profiling result: {slot_id!r}")
                samples[slot_id].append(float(result["worker_finished_ms"] - result["worker_started_ms"]))
        measurements = []
        for slot in slots:
            values = samples[slot["slot_id"]]
            measurements.append({
                "task": slot["task"],
                "latency_mean_ms": statistics.fmean(values),
                "latency_std_ms": statistics.pstdev(values) if len(values) > 1 else 0.0,
                "sample_count": len(values),
            })
        return {
            "concurrency": len(slots),
            "concurrent_tasks": list(combination),
            "scenario_id": f"n{len(slots)}-{'-'.join(combination)}",
            "measurements": measurements,
        }
    finally:
        for slot in slots:
            slot["worker"].stop()
        result_queue.close()
        result_queue.join_thread()


def run(args: argparse.Namespace) -> Path:
    if args.iterations < 1:
        raise ValueError("--iterations must be positive")
    args.data_root = args.data_root.resolve()
    args.runtime_config = load_yaml_config(args.default_config)
    tasks = _parse_tasks(args.tasks)
    if args.max_concurrency is not None and args.max_concurrency < 1:
        raise ValueError("--max-concurrency must be positive")
    if args.role == "client":
        maximum = len(tasks)
        if args.max_concurrency is not None:
            maximum = min(maximum, args.max_concurrency)
    else:
        maximum = args.max_concurrency or len(tasks)
    levels = _parse_levels(args.concurrency, maximum if args.role == "client" or args.concurrency is None else None)
    scenarios = _scenarios(tasks, levels)
    source = runner._frame(args)
    motion_frame = runner._motion_input(args, source)
    motion = runner._motion_result(args, motion_frame)
    prepared = (
        source,
        motion_frame,
        motion,
        runner._avatar_state(args),
    )
    result = {"schema_version": 1, "measurement": "worker service time (worker_started_ms to worker_finished_ms)", "role": args.role, "iterations": args.iterations, "tasks": tasks, "experiments": [_profile_combination(args.role, workers, args, prepared) for workers in scenarios]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return args.output


def main() -> None:
    output = run(parse_args())
    print(f"[Success] Contention profiling data exported to: '{output}'")


if __name__ == "__main__":
    main()
