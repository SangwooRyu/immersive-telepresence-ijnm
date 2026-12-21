"""Profile one emulation task with its real spawned worker process.

The runner is intentionally small.  It starts the same client worker handler
and preload function as :class:`emulation.client.server.ClientRuntime`, then
submits one kind of normal emulation task to its one dedicated worker process.
There is no gRPC, Session, or pipeline scheduling here: the reported latency
is only the worker service time.  This makes it useful for the simulator's
per-task profiles while still measuring the current stage implementation.

Examples::

    conda run -n vv-sim python -m emulation.profiling.runner
    conda run -n vv-sim python -m emulation.profiling.runner \\
        --task motion --iterations 100
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from common.config import DEFAULT_RUNTIME_CONFIG_PATH, PROJECT_ROOT, load_task_config, load_yaml_config
from emulation.client.workers import QueueWorker, create_queue, start_queue_worker
from emulation.common.messages import StreamMessage
from emulation.common.resources import MachineResourceMonitor


PROFILE_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROFILE_ROOT / "data"
TASKS = ("landmark", "motion", "rendering", "personalization")

_WORKER_SPECS = {
    "landmark": (
        "emulation.client.tasks:run_landmark_task",
        "emulation.client.tasks:preload_landmark_stage",
    ),
    "motion": (
        "emulation.client.tasks:run_motion_task",
        "emulation.client.tasks:preload_motion_stage",
    ),
    "rendering": (
        "emulation.client.tasks:run_peer_task",
        "emulation.client.tasks:preload_rendering_stage",
    ),
    "personalization": (
        "emulation.profiling.tasks:run_personalization_task",
        "emulation.profiling.tasks:preload_personalization_stage",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile one current emulation task.")
    parser.add_argument("--task", choices=TASKS, default="landmark")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--avatar-id", default="id1")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--frame", type=Path, default=None)
    parser.add_argument("--default-config", type=Path, default=DEFAULT_RUNTIME_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROFILE_ROOT / "result")
    return parser.parse_args()


def _frame(args: argparse.Namespace) -> dict[str, Any]:
    path = args.frame or args.data_root / args.avatar_id / "ori_imgs" / "0.jpg"
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"profile frame does not exist: {path}")
    return {
        "frame_idx": 0,
        "payload": {"image_path": str(path), "image_bytes": path.read_bytes()},
        "timestamps": {},
    }


def _receive(result_queue: Any, expected: int, timeout_sec: float = 600.0) -> list[dict[str, Any]]:
    results = []
    deadline = time.monotonic() + timeout_sec
    while len(results) < expected:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out waiting for {expected} task results; got {len(results)}")
        try:
            message = result_queue.get(timeout=remaining)
        except queue.Empty as error:
            raise TimeoutError(f"timed out waiting for {expected} task results") from error
        if not isinstance(message, dict):
            continue
        if not message.get("ok", False):
            raise RuntimeError(str(message.get("error", "worker task failed")))
        results.append(message)
    return results


def _start_worker(args: argparse.Namespace, result_queue: Any) -> QueueWorker:
    handler_path, preload_path = _WORKER_SPECS[args.task]
    queue_maxsize = 0 if args.task == "rendering" else int(args.runtime_config["queues"]["maxsize"])
    preload_payload: dict[str, Any] | None = None
    if args.task == "rendering":
        preload_payload = {"data_root": str(args.data_root)}
    elif args.task == "personalization":
        preload_payload = {"client_id": "profile-source"}
    return start_queue_worker(
        name=f"profile-{args.task}-worker",
        maxsize=queue_maxsize,
        result_queue=result_queue,
        handler_path=handler_path,
        preload_handler_path=preload_path,
        preload_payload=preload_payload,
    )


def _run_once(worker: QueueWorker, task: dict[str, Any], result_queue: Any) -> dict[str, Any]:
    worker.submit(task)
    return _receive(result_queue, 1)[0]


def _motion_input(args: argparse.Namespace, source_frame: dict[str, Any]) -> dict[str, Any]:
    """Build motion input through the actual landmark worker, outside timing."""
    result_queue = create_queue(0)
    worker = None
    try:
        worker = start_queue_worker(
            "profile-input-landmark-worker",
            int(args.runtime_config["queues"]["maxsize"]),
            result_queue,
            *_WORKER_SPECS["landmark"],
        )
        result = _run_once(worker, {"task_name": "landmark", "frame": source_frame, "use_breakdown": True}, result_queue)
        prepared = {"frame_idx": source_frame["frame_idx"], "payload": dict(source_frame["payload"]), "timestamps": {}}
        prepared["payload"]["kpt_original"] = result["result"]["kpt_original"]
        return prepared
    finally:
        if worker is not None:
            worker.stop()
        result_queue.close()
        result_queue.join_thread()


def _motion_result(args: argparse.Namespace, motion_frame: dict[str, Any]) -> dict[str, Any]:
    """Run motion once for rendering/personalization input, outside timing."""
    result_queue = create_queue(0)
    worker = None
    try:
        worker = start_queue_worker(
            "profile-input-motion-worker",
            int(args.runtime_config["queues"]["maxsize"]),
            result_queue,
            *_WORKER_SPECS["motion"],
        )
        return _run_once(worker, {"task_name": "motion", "frame": motion_frame, "use_breakdown": True}, result_queue)["result"]
    finally:
        if worker is not None:
            worker.stop()
        result_queue.close()
        result_queue.join_thread()


def _avatar_state(args: argparse.Namespace) -> bytes:
    """Export the same initial avatar state the runtime supplies to peer rendering."""
    result_queue = create_queue(0)
    worker = None
    try:
        worker = start_queue_worker(
            "profile-avatar-export-worker",
            int(args.runtime_config["queues"]["maxsize"]),
            result_queue,
            *_WORKER_SPECS["personalization"],
            preload_payload={"client_id": "profile-source"},
        )
        result = _run_once(
            worker,
            {
                "client_id": "profile-source",
                "task_name": "avatar_export",
                "use_breakdown": True,
            },
            result_queue,
        )["result"]
        state = result.get("avatar_state_bytes")
        if not isinstance(state, bytes):
            raise RuntimeError("avatar export returned no avatar_state_bytes")
        return state
    finally:
        if worker is not None:
            worker.stop()
        result_queue.close()
        result_queue.join_thread()


def _task(args: argparse.Namespace, frame: dict[str, Any], motion: dict[str, Any] | None) -> dict[str, Any]:
    if args.task == "landmark":
        return {"task_name": "landmark", "frame": frame, "use_breakdown": True}
    if args.task == "motion":
        return {"task_name": "motion", "frame": frame, "use_breakdown": True}
    if args.task == "personalization":
        assert motion is not None
        return {
            "client_id": "profile-source",
            "pipeline_name": "personalization",
            "task_name": "update",
            "frame_idx": 0,
            "image_bytes": frame["payload"]["image_bytes"],
            "motion": motion,
            "use_breakdown": True,
        }
    assert motion is not None
    return {
        "pipeline_name": "peer",
        "task_name": "rendering",
        "source_client_id": "profile-source",
        "message": StreamMessage(
            message_type="motion.frame",
            sender_id="profile-source",
            session_id="profile-session",
            payload={"frame_idx": 0, "avatar_id": args.avatar_id, "motion": motion, "timestamps": {}},
        ).to_dict(),
        "use_breakdown": True,
    }


class _ResourceSampler:
    """Sample system resources as an increase over the pre-worker baseline."""

    def __init__(self, monitor: MachineResourceMonitor, baseline: Any) -> None:
        self.monitor = monitor
        self.baseline_ram_mb = float(baseline.ram_used_mb)
        self.baseline_vram_mb = float(baseline.vram_used_mb)
        self.samples: list[dict[str, float]] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            snapshot = self.monitor.snapshot(int(time.time() * 1000))
            self.samples.append({
                "cpu": snapshot.cpu_util,
                "ram": max(0.0, snapshot.ram_used_mb - self.baseline_ram_mb),
                "vram": max(0.0, snapshot.vram_used_mb - self.baseline_vram_mb),
                "gpu": snapshot.gpu_util,
            })
            self.stop_event.wait(0.005)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> dict[str, float]:
        self.stop_event.set()
        self.thread.join(timeout=1.0)
        if not self.samples:
            return {key: 0.0 for key in ("avg_cpu_percent", "avg_ram_mb", "avg_vram_mb", "avg_gpu_percent", "peak_ram_mb", "peak_vram_mb", "peak_gpu_percent")}
        mean = lambda name: statistics.fmean(sample[name] for sample in self.samples)
        peak = lambda name: max(sample[name] for sample in self.samples)
        return {"avg_cpu_percent": mean("cpu"), "avg_ram_mb": mean("ram"), "avg_vram_mb": mean("vram"), "avg_gpu_percent": mean("gpu"), "peak_ram_mb": peak("ram"), "peak_vram_mb": peak("vram"), "peak_gpu_percent": peak("gpu")}


def _result_size(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value.encode())
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, dict):
        return sum(_result_size(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_result_size(item) for item in value)
    if hasattr(value, "nbytes"):
        return int(value.nbytes)
    return 8 if isinstance(value, (int, float, bool)) else 0


def _mbit(size_bytes: int) -> float:
    return size_bytes * 8.0 / 1_000_000.0


def _avatar_export_sizes(worker: QueueWorker, result_queue: Any) -> dict[str, int]:
    """Return avatar snapshot sizes after the profiled training updates."""
    sizes = {}
    for include_training, name in ((False, "avatar_export"), (True, "avatar_export_with_training")):
        result = _run_once(
            worker,
            {
                "client_id": "profile-source",
                "task_name": "avatar_export",
                "include_personalization_state": include_training,
                "use_breakdown": True,
            },
            result_queue,
        )["result"]
        state = result.get("avatar_state_bytes") if isinstance(result, dict) else None
        if not isinstance(state, bytes):
            raise RuntimeError("personalization avatar export returned no avatar state")
        sizes[name] = len(state)
    return sizes


def _io_metrics(
    args: argparse.Namespace,
    source_frame: dict[str, Any],
    profile_frame: dict[str, Any],
    motion: dict[str, Any] | None,
    task_result: Any,
    avatar_export_sizes: dict[str, int],
) -> dict[str, float | int]:
    """Measure only the task payloads, excluding worker/result envelope fields."""
    raw_image_size = len(source_frame["payload"]["image_bytes"])
    if args.task == "landmark":
        input_size = raw_image_size
        output_size = _result_size(task_result["kpt_original"])
    elif args.task == "motion":
        input_size = raw_image_size + _result_size(profile_frame["payload"]["kpt_original"])
        output_size = _result_size({
            "camera_param": task_result["camera_param"],
            "flame_param": task_result["flame_param"],
        })
    elif args.task == "rendering":
        assert motion is not None
        input_size = _result_size(motion)
        output_size = len(task_result["rendering"]["render_bytes"])
    else:
        assert motion is not None
        input_size = raw_image_size + _result_size(motion)

    metrics: dict[str, float | int] = {
        "input_size_bytes": input_size,
        "input_mbit": _mbit(input_size),
    }
    if args.task != "personalization":
        metrics.update({
            "output_size_bytes": output_size,
            "output_mbit": _mbit(output_size),
        })
    else:
        avatar_export_size = avatar_export_sizes["avatar_export"]
        with_training_size = avatar_export_sizes["avatar_export_with_training"]
        metrics.update({
            "avatar_export_size_bytes": avatar_export_size,
            "avatar_export_mbit": _mbit(avatar_export_size),
            "avatar_export_with_training_size_bytes": with_training_size,
            "avatar_export_with_training_mbit": _mbit(with_training_size),
        })
    return metrics


def run(args: argparse.Namespace) -> Path:
    if args.iterations < 1:
        raise ValueError("--iterations must be positive")
    args.data_root = args.data_root.resolve()
    args.runtime_config = load_yaml_config(args.default_config)
    source_frame = _frame(args)
    profile_frame = source_frame
    motion = None
    if args.task in {"motion", "rendering", "personalization"}:
        profile_frame = _motion_input(args, source_frame)
    if args.task in {"rendering", "personalization"}:
        motion = _motion_result(args, profile_frame)

    result_queue = create_queue(int(args.runtime_config["queues"]["result_maxsize"]))
    worker: QueueWorker | None = None
    avatar_export_sizes: dict[str, int] = {}
    resource_monitor = MachineResourceMonitor()
    pre_worker_resources = resource_monitor.snapshot(int(time.time() * 1000))
    try:
        started = time.perf_counter()
        worker = _start_worker(args, result_queue)
        initialization_latency_ms = (time.perf_counter() - started) * 1000.0
        post_worker_resources = resource_monitor.snapshot(int(time.time() * 1000))
        initialization_resources = {
            "init_ram_delta_mb": max(
                0.0,
                post_worker_resources.ram_used_mb - pre_worker_resources.ram_used_mb,
            ),
            "init_vram_delta_mb": max(
                0.0,
                post_worker_resources.vram_used_mb - pre_worker_resources.vram_used_mb,
            ),
        }
        if args.task == "rendering":
            avatar_state = _avatar_state(args)
            _run_once(worker, {"task_name": "avatar_load", "source_client_id": "profile-source", "avatar_state_bytes": avatar_state, "avatar_version": 1, "use_breakdown": True}, result_queue)

        task = _task(args, profile_frame, motion)
        # Fill a personalization window before measuring its first update.
        warmup_count = 1
        if args.task == "personalization":
            warmup_count = int(load_task_config("personalization")["window_size"])
        for _ in range(warmup_count):
            _run_once(worker, task, result_queue)

        sampler = _ResourceSampler(resource_monitor, pre_worker_resources)
        sampler.start()
        latencies: list[float] = []
        last_result: Any = None
        for _ in range(args.iterations):
            worker.submit(task)
            result = _receive(result_queue, 1)[0]
            latencies.append(float(result["worker_finished_ms"] - result["worker_started_ms"]))
            last_result = result["result"]
        resources = sampler.stop()
        if args.task == "personalization":
            avatar_export_sizes = _avatar_export_sizes(worker, result_queue)
    finally:
        if worker is not None:
            worker.stop()
        result_queue.close()
        result_queue.join_thread()

    io_metrics = _io_metrics(
        args,
        source_frame,
        profile_frame,
        motion,
        last_result,
        avatar_export_sizes,
    )
    task_config_name = "landmark_detection" if args.task == "landmark" else ("motion_estimation" if args.task == "motion" else args.task)
    result = {
        "metadata": {
            "task_name": args.task,
            "task_config": {
                "task": load_task_config(task_config_name),
                "data_root": os.path.relpath(args.data_root, PROJECT_ROOT),
                "avatar_id": args.avatar_id,
            },
        },
        "initialization_overhead": {
            "init_latency_ms": initialization_latency_ms,
            **initialization_resources,
        },
        "runtime_performance": {
            "latency_mean_ms": statistics.fmean(latencies),
            "latency_std_ms": statistics.pstdev(latencies) if len(latencies) > 1 else 0.0,
            **resources,
            "task_dependent_metrics": io_metrics,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"result_{args.task}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    output = run(parse_args())
    print(f"[Success] Profiling data exported to: '{output}'")


if __name__ == "__main__":
    main()
