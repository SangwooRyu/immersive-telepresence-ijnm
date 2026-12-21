"""Telepresence environment with discrete control ticks and timestamped execution."""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from common.actions import ACTION_MASK_KEY, KEEP_ACTION, decode_joint_action, valid_action_mask
from common.dqn import ACTION_SIZE, ObservationSpec

try:
    from .nodes import ClientNode, EdgeServer
    from .qoe_manager import QoEModelManager
    from .bandwidth_trace import BandwidthTraceManager
except ImportError:
    from nodes import ClientNode, EdgeServer
    from qoe_manager import QoEModelManager
    from bandwidth_trace import BandwidthTraceManager


class TelepresenceSimEnv(gym.Env):
    """Run client/Edge worker events inside the control and telemetry ticks."""

    metadata = {"render_modes": []}

    def __init__(self, cfg, profile_manager):
        super().__init__()
        if profile_manager is None:
            raise ValueError("TelepresenceSimEnv requires a ProfileManager")
        self.cfg = cfg
        self.profile_manager = profile_manager
        self.max_num_clients = int(cfg["simulation"]["max_num_clients"])
        if self.max_num_clients < 2:
            raise ValueError("simulation.max_num_clients must be at least 2")
        self.active_num_clients = self.max_num_clients
        self.active_node_ids = tuple(range(1, self.max_num_clients + 1))
        self.episode_length = int(cfg["simulation"]["episode_length"])
        self.observation_spec = ObservationSpec.from_dqn_config(cfg["dqn"])
        self.observation_space = self.observation_spec.space
        self.action_space = spaces.Discrete(ACTION_SIZE)

        self.sim_step = 0
        self.edge = None
        self.clients = []
        self._pending_requests = deque()
        self._request_pending_clients = set()
        self._observation_history = None
        self._telemetry_elapsed_ms = 0.0
        self._edge_overload_debt_sec = 0.0
        self._edge_overload_decay_sec = 2.0
        self._edge_overload_reference_sec = 2.0
        self._latest_performance = []
        self.qoe_manager = QoEModelManager(cfg)
        self.bandwidth_trace = BandwidthTraceManager(cfg)

    @property
    def unwrapped(self):
        return self

    @property
    def has_pending_requests(self):
        return bool(self._pending_requests)

    def pop_request(self):
        request = self._pending_requests.popleft()
        self._request_pending_clients.discard(request["client_idx"])
        self.clients[request["client_idx"]].mark_request_consumed()
        return request

    def is_placement_in_cooldown(self, client_idx):
        """Return whether any placement loop for a client is locked."""
        client_idx = int(client_idx)
        if not 0 <= client_idx < self.active_num_clients:
            raise IndexError(f"unknown client_idx: {client_idx}")
        client = self.clients[client_idx]
        return any(
            client.is_placement_locked(request_type)
            for request_type in ("self", "peer", "personalization")
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim_step = 0
        self._pending_requests = deque()
        requested_num_clients = None if options is None else options.get("num_clients")
        if requested_num_clients is None:
            self.active_num_clients = int(
                self.np_random.integers(2, self.max_num_clients + 1)
            )
        else:
            self.active_num_clients = int(requested_num_clients)
            if not 2 <= self.active_num_clients <= self.max_num_clients:
                raise ValueError(
                    "options['num_clients'] must be between 2 and "
                    f"{self.max_num_clients}, got {self.active_num_clients}"
                )
        requested_node_ids = None if options is None else options.get("node_ids")
        if requested_node_ids is not None:
            node_ids = tuple(int(node_id) for node_id in requested_node_ids)
            if len(node_ids) != self.active_num_clients:
                raise ValueError(
                    "options['node_ids'] must contain exactly "
                    f"{self.active_num_clients} IDs, got {len(node_ids)}"
                )
            if len(set(node_ids)) != len(node_ids) or not all(
                1 <= node_id <= self.max_num_clients for node_id in node_ids
            ):
                raise ValueError(
                    "options['node_ids'] must be unique IDs in the range "
                    f"1..{self.max_num_clients}"
                )
            self.active_node_ids = tuple(sorted(node_ids))
        else:
            self.active_node_ids = tuple(sorted(
                int(node_id)
                for node_id in self.np_random.choice(
                    np.arange(1, self.max_num_clients + 1),
                    size=self.active_num_clients,
                    replace=False,
                )
            ))
        self.bandwidth_trace.reset(
            self.np_random,
            num_clients=self.active_num_clients,
            trace_names=None if options is None else options.get("trace_names"),
        )
        self._setup_nodes()
        self._update_client_bandwidths(step_idx=0)
        self._request_pending_clients = set()
        self._reset_observation_history()
        self._latest_performance = [
            {
                "self_fps": 0.0,
                "peer_fps": {},
                "peer_e2e_latency_ms": {},
                "peer_psnr": {},
            }
            for _ in self.clients
        ]
        return self._empty_observation(), {}

    def _setup_nodes(self):
        """Create one edge node and one client node for each configured client."""
        self.edge = EdgeServer(
            cfg=self.cfg,
            profile_manager=self.profile_manager,
            rng=self.np_random,
        )
        qoe_curves = self.qoe_manager.assign_client_curves(
            self.active_num_clients,
            rng=self.np_random,
        )
        self.clients = [
            ClientNode(
                client_id=client_idx,
                node_id=self.active_node_ids[client_idx],
                profile_manager=self.profile_manager,
                cfg=self.cfg,
                rng=self.np_random,
                qoe_curve=qoe_curves[client_idx],
            )
            for client_idx in range(self.active_num_clients)
        ]
        for client in self.clients:
            client.set_expected_peer_ids(
                peer.client_id for peer in self.clients
            )
            self.edge.register_client(client)

    def apply_action(self, action, client_idx):
        """Apply one joint action to the client that made the request."""
        client_idx = int(client_idx)
        if not 0 <= client_idx < self.active_num_clients:
            raise IndexError(f"unknown client_idx: {client_idx}")

        client = self.clients[client_idx]
        self_action, peer_action, personalization_action = (
            KEEP_ACTION if client.is_placement_locked(name) else component
            for name, component in zip(
                ("self", "peer", "personalization"), decode_joint_action(int(action)),
            )
        )
        lock_status = {}
        personalization_was_at_edge = bool(client.placement.personalization[1])
        for request_type, request_action in (
            ("self", self_action),
            ("peer", peer_action),
            ("personalization", personalization_action),
        ):
            client.apply_placement_action(request_type, request_action)
            lock_status[request_type] = client.placement_status(request_type)
        personalization_is_at_edge = bool(client.placement.personalization[1])
        if personalization_was_at_edge != personalization_is_at_edge:
            client.begin_personalization_migration()
            self.edge.submit_personalization_state_transfer(
                client_id=client.client_id,
                to_edge=personalization_is_at_edge,
                created_at_ms=client.sim_time_ms,
                payload_mbit=self._personalization_state_transfer_payload_mbit(client),
            )
        return {
            "client_idx": client_idx,
            "actions": {
                "self": self_action,
                "peer": peer_action,
                "personalization": personalization_action,
            },
            "lock_status": lock_status,
            "placement": client.get_placement(),
        }

    def advance_physical_interval(self):
        """Run causally connected worker and transfer events within one control tick."""
        interval_ms = float(self.cfg["simulation"]["timestep_ms"])
        self._update_client_bandwidths(self.sim_step)
        end_time_ms = self.edge.sim_time_ms + interval_ms

        def submit_personalization(source, output):
            source_id = int(output["source_id"])
            personalization_task = source.prepare_personalization_offload(output)
            if personalization_task is None:
                return
            raw_payload_mbit = self._payload_mbit(
                source, "landmark", "raw_frame"
            )
            motion_payload_mbit = self._payload_mbit(
                source, "motion", "motion"
            )
            self.edge.submit_task(
                client_id=source_id,
                lane="personalization",
                task_names=personalization_task["task_names"],
                source_id=source_id,
                data_type="personalization",
                payload_mbit=0.0,
                input_payload_mbit=(
                    raw_payload_mbit + motion_payload_mbit
                    if not personalization_task["source_at_edge"]
                    else 0.0
                ),
                frame_id=personalization_task["frame_id"],
                created_at_ms=personalization_task["created_at_ms"],
                ready_at_ms=personalization_task["ready_at_ms"],
                source_at_edge=personalization_task["source_at_edge"],
            )

        def route_peer_outputs(output, source_at_edge=None, ready_at_ms=None):
            source_id = int(output["source_id"])
            source = self.clients[source_id]
            if source_at_edge is None:
                source_at_edge = bool(output["at_edge"])
            ready_at_ms = (
                output["ready_at_ms"]
                if ready_at_ms is None
                else float(ready_at_ms)
            )
            for target in self.clients:
                target_id = int(target.client_id)
                if target_id == source_id:
                    continue
                _, edge_rendering_peer_ids = target.placement.peer_loop
                # A peer edge worker consumes motion, regardless of whether
                # rendering itself is local or on the Edge.  The rendered
                # frame payload is only used for the return transfer.
                motion_payload_mbit = self._payload_mbit(
                    source, "motion", "motion"
                )
                if source_id in edge_rendering_peer_ids:
                    self.edge.submit_task(
                        client_id=target_id,
                        lane="peer",
                        task_names=target.peer_pipeline,
                        source_id=source_id,
                        target_id=target_id,
                        data_type="render",
                        payload_mbit=self._peer_output_payload_mbit(target),
                        input_payload_mbit=motion_payload_mbit,
                        frame_id=output["frame_id"],
                        created_at_ms=output["created_at_ms"],
                        ready_at_ms=ready_at_ms,
                        source_at_edge=source_at_edge,
                    )
                else:
                    self.edge.submit_data(
                        source_id=source_id,
                        target_id=target_id,
                        data_type="motion",
                        frame_id=output["frame_id"],
                        created_at_ms=output["created_at_ms"],
                        ready_at_ms=ready_at_ms,
                        payload_mbit=motion_payload_mbit,
                        source_at_edge=source_at_edge,
                    )

        def route_client_outputs(outputs):
            for output in outputs:
                source_id = int(output["source_id"])
                source = self.clients[source_id]
                if output["at_edge"] and output["task_names"]:
                    self.edge.submit_task(
                        client_id=source_id, lane="self",
                        task_names=tuple(output["task_names"]), source_id=source_id,
                        target_id=None, data_type="self", payload_mbit=0.0,
                        input_payload_mbit=self._self_output_payload_mbit(source),
                        frame_id=output["frame_id"], created_at_ms=output["created_at_ms"],
                        ready_at_ms=output["ready_at_ms"], source_at_edge=False,
                    )
                if not output["at_edge"]:
                    submit_personalization(source, output)
                    route_peer_outputs(output, source_at_edge=False)

        def route_edge_completions(tasks):
            for task in tasks:
                if task["lane"] == "personalization":
                    self.clients[int(task["client_id"])].complete_personalization_offload(
                        now_ms=task["completed_at_ms"]
                    )
            for task in tasks:
                source = self.clients[int(task["client_id"])]
                if task["lane"] == "self":
                    output = {
                        "source_id": task["client_id"], "frame_id": task["frame_id"],
                        "created_at_ms": task["created_at_ms"],
                        "ready_at_ms": task["completed_at_ms"],
                        "at_edge": True, "task_names": (),
                    }
                    submit_personalization(source, output)
                    if source.placement.personalization[0]:
                        # Emulation returns the owner's Edge motion through
                        # Session before local personalization can use it.
                        self.edge.submit_data(
                            source_id=source.client_id, target_id=source.client_id,
                            data_type="personalization_motion", frame_id=task["frame_id"],
                            created_at_ms=task["created_at_ms"], ready_at_ms=task["completed_at_ms"],
                            payload_mbit=self._payload_mbit(source, "motion", "motion"),
                            source_at_edge=True,
                        )
                    route_peer_outputs(output, source_at_edge=True)

        completed_tasks = []
        deliveries = []
        now_ms = self.edge.sim_time_ms
        # External action/telemetry ticks remain unchanged. Internal work is
        # driven by its own timestamps, including zero-duration causal chains.
        while True:
            self.edge.sim_time_ms = now_ms
            for client in self.clients:
                client.sim_time_ms = now_ms
                client.process_events()
            edge_outcome = self.edge.advance_time(
                0.0, start_work=False, integrate_resources=False
            )
            completed_tasks.extend(edge_outcome["completed_tasks"])
            deliveries.extend(edge_outcome["deliveries"])
            route_edge_completions(edge_outcome["completed_tasks"])
            for client in self.clients:
                route_client_outputs(client.drain_self_outputs())
                for event in client.drain_avatar_sync_events():
                    self.edge.submit_avatar_sync(
                        source_id=client.client_id, version=event["iteration"],
                        created_at_ms=event.get("created_at_ms", now_ms),
                        payload_mbit=self._avatar_sync_payload_mbit(client),
                        source_at_edge=event["source_at_edge"],
                    )
            # All completions and arrivals above are visible to contention
            # estimation before any newly ready workers start.
            for client in self.clients:
                client.start_ready_work()
            edge_outcome = self.edge.advance_time(
                0.0, integrate_resources=False
            )
            completed_tasks.extend(edge_outcome["completed_tasks"])
            deliveries.extend(edge_outcome["deliveries"])
            route_edge_completions(edge_outcome["completed_tasks"])
            next_ms = min(self.edge.next_event_time_ms(),
                          *(client.next_event_time_ms() for client in self.clients))
            if next_ms > end_time_ms + 1e-6:
                break
            now_ms = max(now_ms, next_ms)
        self.edge.sim_time_ms = end_time_ms
        self.edge._advance_resources(interval_ms)
        client_outcomes = []
        for client in self.clients:
            client.sim_time_ms = end_time_ms
            client._advance_resources(interval_ms)
            client_outcomes.append(client.workload_snapshot())
        edge_outcome["completed_tasks"] = completed_tasks
        edge_outcome["deliveries"] = deliveries
        self._update_edge_overload_debt(interval_ms)
        self.sim_step += 1
        self._telemetry_elapsed_ms += interval_ms
        telemetry_interval_ms = (
            float(self.cfg["telemetry"]["client_telemetry_interval_sec"]) * 1000.0
        )
        telemetry_recorded = False
        if self._telemetry_elapsed_ms + 1e-6 >= telemetry_interval_ms:
            self._telemetry_elapsed_ms -= telemetry_interval_ms
            throughput = self.edge.get_network_throughput(
                telemetry_interval_ms / 1000.0
            )
            self._record_observation_state(throughput)
            # Score the just-completed window, once per telemetry sample.
            client_outcomes = self._add_reward_metrics(client_outcomes)
            telemetry_recorded = True
        self._generate_requests()
        if telemetry_recorded:
            # The snapshot above belongs to the completed telemetry window.
            # Start the next window explicitly; comparing the floating-point
            # accumulator with exactly 0.0 is unsafe for a 33.333333 ms step.
            for client in self.clients:
                client.reset_performance_window()
        truncated = self.sim_step >= self.episode_length
        return (
            self._empty_observation(),
            client_outcomes,
            False,
            truncated,
            {
                "sim_step": self.sim_step,
                "edge": edge_outcome,
                "edge_timing": self.edge.get_worker_timing()
                if telemetry_recorded else {},
                "workload": self.edge.get_workload_telemetry()
                if telemetry_recorded else {},
                "telemetry_recorded": telemetry_recorded,
                "throughput": throughput if telemetry_recorded else {},
                "performance": [dict(performance) for performance in self._latest_performance]
                if telemetry_recorded else [],
            },
        )

    def _update_client_bandwidths(self, step_idx):
        bandwidths = self.bandwidth_trace.get_bandwidths(
            step_idx,
            rng=self.np_random,
        )
        for client, bandwidth in zip(self.clients, bandwidths):
            client.update_bandwidth(bandwidth)

    def get_client_observation(self, client_idx, request=None):
        """Build the observation for the client that owns a request."""
        client_idx = int(client_idx)
        if not 0 <= client_idx < self.active_num_clients:
            raise IndexError(f"unknown client_idx: {client_idx}")
        request_state = self._request_state(request, client_idx)
        history = self._observation_history
        window = int(self.cfg["dqn"]["observation_window_size"])
        observation = {
            "edge_status_history": self._history_array(history["edge"], window, 4),
            "target_client_resource_history": self._history_array(
                history["client"][client_idx], window, 4
            ),
            "target_client_network_history": self._history_array(
                history["network"][client_idx], window, 2
            ),
            "target_client_qoe_history": self._history_array(
                history["qoe"][client_idx], window, 3
            ),
            "target_client_provided_qoe_history": self._history_array(
                history["provided_qoe"][client_idx], window, 3
            ),
            "client_count": np.array(
                [self._norm_ref(self.active_num_clients, self.cfg["dqn"]["ref_value"]["client_count"])],
                dtype=np.float32,
            ),
            "request_state": request_state,
        }
        if self.observation_spec.use_action_mask:
            # Peer's first list includes all peers; other loops list local work.
            counts = tuple(
                (len(edge), len(items) + (0 if name == "peer" else len(edge)))
                for name, (items, edge) in self.clients[client_idx].get_placement().items()
            )
            cooldowns = tuple(
                self.clients[client_idx].is_placement_locked(name)
                for name in ("self", "peer", "personalization")
            )
            observation[ACTION_MASK_KEY] = valid_action_mask(counts, cooldowns).astype(np.float32)
        return observation

    @staticmethod
    def _history_array(rows, window, width):
        values = [np.asarray(row, dtype=np.float32) for row in rows]
        values = values[-window:]
        padding = [np.zeros(width, dtype=np.float32)] * (window - len(values))
        return np.asarray(padding + values, dtype=np.float32)

    def _reset_observation_history(self):
        window = int(self.cfg["telemetry"]["edge_telemetry_window_size"])
        self._observation_history = {
            "edge": deque(maxlen=window),
            "client": [deque(maxlen=window) for _ in self.clients],
            "network": [deque(maxlen=window) for _ in self.clients],
            "qoe": [deque(maxlen=window) for _ in self.clients],
            "provided_qoe": [deque(maxlen=window) for _ in self.clients],
        }
        self._telemetry_elapsed_ms = 0.0
        self._edge_overload_debt_sec = 0.0

    def _record_observation_state(self, throughput=None):
        if self._observation_history is None:
            return
        refs = self.cfg["dqn"]["ref_value"]
        edge = self.edge.instantaneous_resource_utilization()
        self._observation_history["edge"].append(
            [edge["cpu_util"], edge["gpu_util"], edge["vram_util"], edge["ram_util"]]
        )
        throughput = throughput or {"uplink_mbps": {}, "downlink_mbps": {}}
        for idx, client in enumerate(self.clients):
            resources = client.instantaneous_resource_utilization()
            self._observation_history["client"][idx].append(
                [
                    resources["cpu_util"],
                    resources["gpu_util"],
                    resources["vram_util"],
                    resources["ram_util"],
                ]
            )
            performance = client.performance_snapshot()
            self._latest_performance[idx] = performance
            self._observation_history["network"][idx].append(
                [
                    self._norm_mbps(
                        throughput["uplink_mbps"].get(idx, 0.0)
                    ),
                    self._norm_mbps(
                        throughput["downlink_mbps"].get(idx, 0.0)
                    ),
                ]
            )
            peer_fps = list(performance["peer_fps"].values())
            peer_latency = list(performance["peer_e2e_latency_ms"].values())
            self._observation_history["qoe"][idx].append(
                [
                    self._norm_ref(
                        sum(peer_fps) / len(peer_fps) if peer_fps else 0.0,
                        refs["fps"],
                    ),
                    self._norm_ref(
                        sum(peer_latency) / len(peer_latency)
                        if peer_latency
                        else 0.0,
                        refs["latency_ms"],
                    ),
                    self._norm_ref(
                        sum(performance["peer_psnr"].values())
                        / len(performance["peer_psnr"])
                        if performance["peer_psnr"]
                        else 0.0,
                        refs["psnr"],
                    ),
                ]
            )

        # All receivers must have this tick's snapshot before reversing the
        # source/receiver direction to calculate each source's provided QoE.
        for idx in range(len(self.clients)):
            receivers = [
                performance
                for receiver_idx, performance in enumerate(self._latest_performance)
                if receiver_idx != idx
            ]
            provided_qoe = []
            for metric, reference in (
                ("peer_fps", "fps"),
                ("peer_e2e_latency_ms", "latency_ms"),
                ("peer_psnr", "psnr"),
            ):
                values = [
                    performance[metric][idx]
                    for performance in receivers if idx in performance[metric]
                ]
                provided_qoe.append(self._norm_ref(
                    np.mean(values) if values else 0.0, refs[reference]
                ))
            self._observation_history["provided_qoe"][idx].append(provided_qoe)

    def _request_state(self, request, client_idx):
        state = np.zeros(
            self.observation_spec.request_state_size,
            dtype=np.float32,
        )
        client = self.clients[client_idx]
        refs = self.cfg["dqn"]["ref_value"]
        state[0] = self._norm_ref(
            client.capacity.ram_mb,
            refs["ram_mb"],
        )
        state[1] = self._norm_ref(
            client.capacity.vram_mb,
            refs["vram_mb"],
        )
        self_tasks = max(len(self.cfg["pipelines"]["self"]["tasks"]), 1)
        rendering_peers = max(
            len(client.placement.peer_loop[0]),
            1,
        )
        state[2] = float(len(client.placement.self_loop[1])) / self_tasks
        state[3] = float(len(client.placement.peer_loop[1])) / rendering_peers
        state[4] = float(bool(client.placement.personalization[1]))
        return state

    @staticmethod
    def _norm_ref(value, reference):
        return max(float(value), 0.0) / max(float(reference), 1e-6)

    @staticmethod
    def _norm_signed_ref(value, reference):
        value = float(value) / max(float(reference), 1e-6)
        return float(np.clip(value, -1.0, 1.0))

    def _norm_mbps(self, value):
        value = max(float(value), 0.0)
        reference = max(float(self.cfg["dqn"]["ref_value"]["network_mbps"]), 1e-6)
        return float(np.log1p(value) / np.log1p(reference))

    def _generate_requests(self):
        now_ms = self.edge.sim_time_ms
        for client in self.clients:
            client_id = int(client.client_id)
            request = client.generate_placement_request(now_ms)
            if request is not None and client_id not in self._request_pending_clients:
                self._pending_requests.append(request)
                self._request_pending_clients.add(client_id)

    def _payload_mbit(self, client, task_name, payload_name):
        return self.profile_manager.get_payload_mbit(
            node_id=client.node_id,
            task_name=task_name,
            payload_name=payload_name,
        )

    def _self_output_payload_mbit(self, client):
        local_tasks, edge_tasks = client.placement.self_loop
        if not edge_tasks:
            return self._payload_mbit(client, "motion", "motion")
        # When landmark is also offloaded, the first edge stage receives the
        # original camera frame.  The motion-sized payload is only appropriate
        # when the self output has already produced motion locally.
        if "landmark" in edge_tasks:
            return self._payload_mbit(client, "landmark", "raw_frame")
        if "landmark" in local_tasks:
            return self._payload_mbit(client, "landmark", "raw_frame") + self._payload_mbit(
                client, "landmark", "landmark"
            )
        # The remaining supported split is landmark-local / motion-edge.  The
        # emulation sends the original image together with landmark output.
        return self._payload_mbit(client, "landmark", "raw_frame") + self._payload_mbit(
            client, "landmark", "landmark"
        )

    def _peer_output_payload_mbit(self, client):
        # Initial avatar's jpeg size is similar to the profiled size,
        # But personalized avatar's jpeg size is about 2x the profiled size.
        return 2.0 * self._payload_mbit(client, "rendering", "rendered_frame")

    def _avatar_sync_payload_mbit(self, client):
        return self.profile_manager.get_payload_mbit(
            node_id=client.node_id,
            task_name="personalization",
            payload_name="avatar",
        )

    def _personalization_state_transfer_payload_mbit(self, client):
        """Approximate weights + iteration with the optimizer-free avatar size."""
        # Reuse existing profiles; omit the small iteration/serialization overhead.
        return self.profile_manager.get_payload_mbit(
            node_id=client.node_id,
            task_name="personalization",
            payload_name="avatar", # "avatar_with_training"
        )

    def compute_client_reward(self, client_idx, decision, next_obs):
        """Compute delayed QoE reward."""
        outcomes = decision.get("outcomes", [])
        if not outcomes:
            return 0.0
        reward_cfg = self.cfg["dqn"]["reward"]
        reward = float(np.mean([
            reward_cfg["w_received_qoe"] * outcome["received_qoe"]
            + reward_cfg["w_provided_qoe"] * outcome["provided_qoe"]
            # - reward_cfg["w_resource_violation"] * outcome["resource_violation"]
            for outcome in outcomes
        ]))
        return float(reward)

    def _add_reward_metrics(self, client_outcomes):
        """Attach directional received/provided QoE and resource metrics."""
        dqn_cfg = self.cfg["dqn"]
        reward_cfg = dqn_cfg["reward"]
        refs = dqn_cfg["ref_value"]
        performances = self._latest_performance

        def normalize_latency_violation(latency_ms):
            target = max(float(reward_cfg["target_latency_ms"]), 1e-6)
            max_latency = max(float(reward_cfg["max_latency_ms"]), target + 1e-6)
            return float(np.clip(
                (float(latency_ms) - target) / (max_latency - target), 0.0, 1.0
            ))

        def resource_violation(edge, client):
            """Return the bounded over-capacity ratio across edge and client resources."""
            max_ratio = max(
                edge.resources.cpu_ratio,
                edge.resources.gpu_ratio,
                edge.resources.ram_ratio,
                edge.resources.vram_ratio,
                client.resources.cpu_ratio,
                client.resources.gpu_ratio,
                client.resources.ram_ratio,
                client.resources.vram_ratio,
            )
            return min(max(0.0, max_ratio - 1.0), 1.0)

        def directional_qoe(fps_values, psnr_values, latency_values):
            peer_ids = set(fps_values) | set(psnr_values) | set(latency_values)
            if not peer_ids:
                return 0.0
            scores = []
            for peer_id in peer_ids:
                fps_norm = float(np.clip(
                    fps_values.get(peer_id, 0.0)
                    / max(float(refs["fps"]), 1e-6),
                    0.0,
                    1.0,
                ))
                psnr_norm = float(np.clip(
                    psnr_values.get(peer_id, 0.0)
                    / max(float(refs["psnr"]), 1e-6),
                    0.0,
                    1.0,
                ))
                latency_violation = normalize_latency_violation(
                    latency_values.get(peer_id, 0.0)
                )
                scores.append(
                    reward_cfg["w_fps"] * fps_norm
                    + reward_cfg["w_psnr"] * psnr_norm
                    - reward_cfg["w_latency"] * latency_violation
                )
            return float(np.mean(scores))

        reward_outcomes = []
        for idx, client in enumerate(self.clients):
            raw = client_outcomes[idx]
            received = performances[idx]
            received_qoe = directional_qoe(
                received["peer_fps"],
                received["peer_psnr"],
                received["peer_e2e_latency_ms"],
            )
            provided_qoe = directional_qoe(
                {
                    peer_id: performance["peer_fps"][idx]
                    for peer_id, performance in enumerate(performances)
                    if idx in performance["peer_fps"]
                },
                {
                    peer_id: performance["peer_psnr"][idx]
                    for peer_id, performance in enumerate(performances)
                    if idx in performance["peer_psnr"]
                },
                {
                    peer_id: performance["peer_e2e_latency_ms"][idx]
                    for peer_id, performance in enumerate(performances)
                    if idx in performance["peer_e2e_latency_ms"]
                },
            )
            outcome = {
                **raw,
                "received_qoe": received_qoe,
                "provided_qoe": provided_qoe,
                "resource_violation": resource_violation(self.edge, client),
            }
            reward_outcomes.append(outcome)
        return reward_outcomes

    def _update_edge_overload_debt(self, interval_ms):
        """Track recent shared-edge overload without unbounded accumulation."""
        interval_sec = max(float(interval_ms) / 1000.0, 0.0)

        def pressure(ratio):
            excess = max(0.0, float(ratio) - 1.0)
            return excess / (1.0 + excess)

        current_pressure = max(
            pressure(self.edge.resources.cpu_ratio),
            pressure(self.edge.resources.gpu_ratio),
            pressure(self.edge.resources.ram_ratio),
            pressure(self.edge.resources.vram_ratio),
        )
        decay = np.exp(-interval_sec / max(self._edge_overload_decay_sec, 1e-6))
        self._edge_overload_debt_sec = (
            self._edge_overload_debt_sec * decay
            + current_pressure * interval_sec
        )

    def step(self, action):
        """Gym compatibility adapter.

        The explicit training loop in simulation.main does not use this
        adapter. It is kept only because Gym environments expose step().
        """
        raise NotImplementedError("use the explicit simulation.main loop")

    def _empty_observation(self):
        return self.get_client_observation(0)
