import os
import json


# emulation profiling avatar export: 2,100,269 bytes * 8 / 1,000,000.
AVATAR_UPDATE_MBIT = 16.802152
# emulation profiling avatar export with optimizer/training state: 6,304,395 bytes.
AVATAR_STATE_WITH_TRAINING_MBIT = 50.43516
# profiling/data/id1/ori_imgs/0.jpg: 34,734 bytes * 8 / 1,000,000.
FRAME_MBIT = 0.277872


class ProfileManager:
    """
    0번(Edge) 및 1~N번(Clients) 노드의 태스크별 JSON 프로파일을 로드하고 관리
    """
    DEFAULT_RESOURCE_CAPACITY = {
        "cpu_max_percent": 100.0,
        "gpu_max_percent": 100.0,
        "ram_mb": 0.0,
        "vram_mb": 0.0,
        "edge_one_way_delay_ms": 1.0,
    }
    DEFAULT_PAYLOAD_MBIT = {
        "raw_frame": FRAME_MBIT,
        "landmark": FRAME_MBIT, # although landmark is small, need to send raw frame together to run motion estimation
        "motion": 0.01,
        "avatar": AVATAR_UPDATE_MBIT,
        "avatar_with_training": AVATAR_STATE_WITH_TRAINING_MBIT,
        "rendered_frame": FRAME_MBIT,
        "camera_frame_mbit": FRAME_MBIT,
        "processed_frame_mbit": FRAME_MBIT,
        "motion_param_mbit": 0.01,
        "avatar_update_mbit": AVATAR_UPDATE_MBIT,
    }

    def __init__(self, root_path, num_clients):
        self.root_path = root_path
        self.num_clients = num_clients
        self.node_specs = {}
        
        self.task_files = {
            "landmark": "result_landmark.json",
            "motion": "result_motion.json",
            "personalization": "result_personalization.json",
            "rendering": "result_rendering.json"
        }
        
        self.profiles = {}
        self.contention_coefficients = {}
        self.contention_latency_profiles = {}
        self.contention_latency_std_profiles = {}
        self._load_node_specs()
        self._load_all_profiles()

    def _load_node_specs(self):
        spec_path = os.path.join(self.root_path, "node_specs.json")
        if not os.path.exists(spec_path):
            return

        with open(spec_path, "r") as f:
            data = json.load(f)
        self.node_specs = data.get("nodes", {})

    def get_node_spec(self, node_id):
        return self.node_specs.get(str(node_id), {})

    def get_resource_capacity(self, node_id):
        spec = self.get_node_spec(node_id)
        cpu_spec = spec.get("cpu", {})
        gpu_spec = spec.get("gpu", {})
        cpu_max_percent = cpu_spec.get("max_percent")

        capacity = {
            name: self.DEFAULT_RESOURCE_CAPACITY[name]
            for name in (
                "cpu_max_percent",
                "gpu_max_percent",
                "ram_mb",
                "vram_mb",
            )
        }
        if cpu_max_percent is not None:
            capacity["cpu_max_percent"] = float(cpu_max_percent)
        if spec.get("ram_mb") is not None:
            capacity["ram_mb"] = float(spec["ram_mb"])
        if gpu_spec.get("vram_mb") is not None:
            capacity["vram_mb"] = float(gpu_spec["vram_mb"])
        if gpu_spec.get("max_percent") is not None:
            capacity["gpu_max_percent"] = float(gpu_spec["max_percent"])

        return capacity

    def get_edge_one_way_delay_ms(self, node_id):
        spec = self.get_node_spec(node_id)
        network = spec.get("network", {})
        return float(
            network.get(
                "edge_one_way_delay_ms",
                self.DEFAULT_RESOURCE_CAPACITY["edge_one_way_delay_ms"],
            )
        )

    def _load_all_profiles(self):
        for node_id in range(self.num_clients + 1):
            node_dir = os.path.join(self.root_path, str(node_id))
            self.profiles[node_id] = {}
            
            for task_name, file_name in self.task_files.items():
                file_path = os.path.join(node_dir, file_name)
                if os.path.exists(file_path):
                    with open(file_path, 'r') as f:
                        self.profiles[node_id][task_name] = json.load(f)
                else:
                    # 파일이 없을 시 예외 방지용 Mock 프로파일
                    self.profiles[node_id][task_name] = self._get_fallback_data(task_name)
            self._load_contention_profile(node_id, node_dir)

    def _load_contention_profile(self, node_id, node_dir):
        """Load scenario-aggregated task latency by worker concurrency."""
        path = os.path.join(node_dir, "result_contention.json")
        curves = {}
        std_curves = {}
        try:
            with open(path, "r") as f:
                result = json.load(f)
            grouped = {}
            for experiment in result.get("experiments", []):
                concurrency = int(experiment.get("concurrency", 0))
                for measurement in experiment.get("measurements", []):
                    task_name = measurement.get("task")
                    if task_name not in self.task_files:
                        continue
                    mean_ms = float(measurement.get("latency_mean_ms", 0.0))
                    std_ms = float(measurement.get("latency_std_ms", 0.0))
                    if concurrency > 0 and mean_ms > 0.0:
                        sample_count = max(1, int(measurement.get("sample_count", 1)))
                        grouped.setdefault(task_name, {}).setdefault(concurrency, []).append(
                            (mean_ms, max(0.0, std_ms), sample_count)
                        )

            for task_name, by_concurrency in grouped.items():
                for concurrency, measurements in by_concurrency.items():
                    total_samples = sum(sample_count for _, _, sample_count in measurements)
                    mean_ms = sum(
                        latency_mean_ms * sample_count
                        for latency_mean_ms, _, sample_count in measurements
                    ) / total_samples
                    # Combine each scenario's within-sample variance with the
                    # variance between scenarios, rather than retaining only
                    # the final scenario encountered in the profile.
                    variance_numerator = sum(
                        (sample_count - 1) * latency_std_ms**2
                        + sample_count * (latency_mean_ms - mean_ms)**2
                        for latency_mean_ms, latency_std_ms, sample_count in measurements
                    )
                    pooled_std_ms = (
                        (variance_numerator / (total_samples - 1)) ** 0.5
                        if total_samples > 1
                        else 0.0
                    )
                    curves.setdefault(task_name, {})[concurrency] = mean_ms
                    std_curves.setdefault(task_name, {})[concurrency] = pooled_std_ms
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            curves = {}
            std_curves = {}
        self.contention_latency_profiles[int(node_id)] = curves
        self.contention_latency_std_profiles[int(node_id)] = std_curves

    def get_task_profile(self, node_id, task_name):
        return self.profiles[node_id][task_name]

    def get_contention_latency_ms(self, node_id, task_name, concurrency):
        """Return an interpolated measured latency, or None if unavailable."""
        curve = self.contention_latency_profiles.get(int(node_id), {}).get(task_name, {})
        if not curve:
            return None
        points = sorted((int(level), float(value)) for level, value in curve.items())
        x = max(1, int(concurrency))
        if x <= points[0][0]:
            return points[0][1]
        if x >= points[-1][0]:
            return points[-1][1]
        for (left_x, left_y), (right_x, right_y) in zip(points, points[1:]):
            if left_x <= x <= right_x:
                fraction = (x - left_x) / float(right_x - left_x)
                return left_y + fraction * (right_y - left_y)
        return points[-1][1]

    def get_contention_latency_std_ms(self, node_id, task_name, concurrency):
        """Return an interpolated measured latency stddev, or None."""
        curve = self.contention_latency_std_profiles.get(int(node_id), {}).get(task_name, {})
        if not curve:
            return None
        points = sorted((int(level), float(value)) for level, value in curve.items())
        x = max(1, int(concurrency))
        if x <= points[0][0]:
            return points[0][1]
        if x >= points[-1][0]:
            return points[-1][1]
        for (left_x, left_y), (right_x, right_y) in zip(points, points[1:]):
            if left_x <= x <= right_x:
                fraction = (x - left_x) / float(right_x - left_x)
                return left_y + fraction * (right_y - left_y)
        return points[-1][1]

    def get_contention_task_count_coeff(self, node_id, default=None):
        """Return the fitted contention coefficient for a simulation node.

        Contention results are optional, so missing or malformed files fall
        back to the coefficient from the shared simulation config.
        """
        node_id = int(node_id)
        if node_id not in self.contention_coefficients:
            result_path = os.path.join(
                self.root_path,
                str(node_id),
                "result_contention.json",
            )
            coefficient = None
            try:
                with open(result_path, "r") as f:
                    result = json.load(f)
                coefficient = result.get("fit", {}).get("task_count_coeff")
                coefficient = float(coefficient) if coefficient is not None else None
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                coefficient = None
            self.contention_coefficients[node_id] = coefficient
        coefficient = self.contention_coefficients[node_id]
        return default if coefficient is None else coefficient

    def get_payload_mbit(self, node_id, task_name, payload_name):
        prof = self.get_task_profile(node_id, task_name)
        runtime = prof.get("runtime_performance", {})
        task_metrics = runtime.get("task_dependent_metrics", {})
        payloads = task_metrics.get("payloads", {})
        aliases = {
            "raw_frame": ("raw_frame", "camera_frame"),
            "landmark": ("landmark", "landmarks", "processed_frame"),
            "motion": ("motion", "motion_param"),
            "avatar": ("avatar", "avatar_update"),
            "avatar_with_training": ("avatar_with_training",),
            "rendered_frame": ("rendered_frame", "processed_frame"),
        }.get(payload_name, (payload_name,))
        for name in aliases:
            if f"{name}_mbit" in payloads:
                return float(payloads[f"{name}_mbit"])
            if f"{name}_bytes" in payloads:
                return float(payloads[f"{name}_bytes"]) * 8.0 / 1_000_000.0
        metric_name = {
            # A raw camera frame is the landmark stage's input, not a generic
            # task input: motion and personalization have compound inputs.
            ("landmark", "raw_frame"): "input_mbit",
            ("landmark", "landmark"): "output_mbit",
            ("motion", "motion"): "output_mbit",
            ("rendering", "rendered_frame"): "output_mbit",
            ("personalization", "avatar"): "avatar_export_mbit",
            ("personalization", "avatar_with_training"): "avatar_export_with_training_mbit",
        }.get((task_name, payload_name))
        if metric_name in task_metrics:
            return float(task_metrics[metric_name])
        output_task_names = {
            "landmark": "landmark",
            "motion": "motion",
            "rendered_frame": "rendering",
        }
        if output_task_names.get(payload_name) == task_name:
            if "output_mbit" in runtime:
                return float(runtime["output_mbit"])
            if "output_size_bytes" in runtime:
                return float(runtime["output_size_bytes"]) * 8.0 / 1_000_000.0
            if "output_mbit" in task_metrics:
                return float(task_metrics["output_mbit"])
            if "output_size_bytes" in task_metrics:
                return float(task_metrics["output_size_bytes"]) * 8.0 / 1_000_000.0
        return float(self.DEFAULT_PAYLOAD_MBIT[payload_name])

    def get_task_resource_usage(self, node_id, task_name):
        prof = self.get_task_profile(node_id=node_id, task_name=task_name)
        runtime = prof.get("runtime_performance", {})
        return {
            "latency_ms": float(runtime.get("latency_mean_ms", 0.0)),
            "latency_std_ms": float(runtime.get("latency_std_ms", 0.0)),
            "cpu_percent": float(runtime.get("avg_cpu_percent", 0.0)),
            "gpu_percent": float(runtime.get("avg_gpu_percent", runtime.get("avg_gpu_util", 0.0))),
            "ram_mb": float(runtime.get("avg_ram_mb", 0.0)),
            "vram_mb": float(runtime.get("avg_vram_mb", 0.0)),
        }

    def _get_fallback_data(self, task_name):
        return {
            "initialization_overhead": {
                "init_vram_delta_mb": 500.0,
                "init_ram_delta_mb": 200.0
            },
            "runtime_performance": {
                "latency_mean_ms": self._fallback_latency_ms(task_name),
                "latency_std_ms": 0.0,
                "avg_cpu_percent": 15.0,
                "avg_gpu_percent": 10.0,
                "avg_ram_mb": 0.0,
                "avg_vram_mb": 150.0,
                "task_dependent_metrics": {
                    "payloads": {
                        "raw_frame_mbit": FRAME_MBIT,
                        "landmark_mbit": FRAME_MBIT,
                        "motion_mbit": 0.01,
                        "avatar_mbit": AVATAR_UPDATE_MBIT,
                        "rendered_frame_mbit": FRAME_MBIT,
                    }
                }
            }
        }

    def _fallback_latency_ms(self, task_name):
        if task_name in ["landmark", "motion"]:
            return 10.0
        if task_name == "personalization":
            return 100.0
        return 15.0
