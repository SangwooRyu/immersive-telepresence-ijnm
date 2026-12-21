"""Client node execution and placement state."""

from collections import deque

try:
    from .edge import EdgeServer
    from .state import (
        NodeCapacity,
        PerformanceMetrics,
        PlacementState,
        PersonalizationLoopState,
        PeerLoopState,
        ResourceRuntimeState,
        SelfLoopState,
    )
    from .latency_model import contention_multiplier
except ImportError:
    from edge import EdgeServer
    from state import (
        NodeCapacity,
        PerformanceMetrics,
        PlacementState,
        PersonalizationLoopState,
        PeerLoopState,
        ResourceRuntimeState,
        SelfLoopState,
    )
    from latency_model import contention_multiplier


class ClientNode:
    """Client node execution and placement state."""

    def __init__(
        self,
        client_id,
        node_id=None,
        profile_manager=None,
        bandwidth=1000.0,
        cfg=None,
        rng=None,
        qoe_curve=None,
    ):
        if cfg is None:
            raise ValueError("ClientNode requires a config")
        self.cfg = cfg
        self.client_id = int(client_id)
        self.node_id = int(self.client_id + 1 if node_id is None else node_id)
        self.profile_manager = profile_manager
        simulation_cfg = self.cfg.get("simulation", {})
        self.personalization_config = self.cfg["personalization"]
        self.client_process_overhead_ms = max(
            0.0,
            float(simulation_cfg.get("client_process_overhead_ms", 0.0)),
        )
        if profile_manager is None:
            raise ValueError("ClientNode requires a ProfileManager")
        self.contention_task_count_coeff = profile_manager.get_contention_task_count_coeff(
            node_id=self.node_id,
            default=None,
        )
        self.bandwidth = float(bandwidth)
        self.rng = rng
        self.qoe_curve = qoe_curve
        self.received_avatar_versions = {}
        self.timestep_ms = float(simulation_cfg["timestep_ms"])
        self.queue_maxsize = int(self.cfg["queues"]["maxsize"])
        if self.queue_maxsize <= 0:
            raise ValueError("queues.maxsize must be greater than zero")
        self.self_stream_fps = float(self.cfg["runtime"]["self_stream_fps"])
        self.self_stream_ms = 1000.0 / max(self.self_stream_fps, 1e-6)
        self.self_pipeline = tuple(self.cfg["pipelines"]["self"]["tasks"])
        self.peer_pipeline = tuple(self.cfg["pipelines"]["peer"]["tasks"])
        self.personalization_task = tuple(
            self.cfg["pipelines"]["personalization"]["tasks"]
        )
        capacity = profile_manager.get_resource_capacity(node_id=self.node_id)
        self.capacity = NodeCapacity(**capacity)
        self.edge_one_way_delay_ms = profile_manager.get_edge_one_way_delay_ms(
            node_id=self.node_id,
        )
        self.resources = ResourceRuntimeState()
        self._expected_peer_ids = ()
        self.placement = self._new_placement_state()
        self.sim_time_ms = 0.0
        self.self_loop_state = SelfLoopState(next_frame_at_ms=self.self_stream_ms)
        self.peer_loop_state = PeerLoopState()
        self.personalization_loop_state = PersonalizationLoopState()
        self.performance_window_sec = 1.0
        self.performance = PerformanceMetrics()
        self._self_window_completed = 0
        self._peer_window = {}
        self._self_outputs = []
        self._interval_gpu_task_count = 0
        self._peer_stage_timing = self._new_peer_stage_timing()
        self._next_request_at_ms = float(
            self.cfg["placement"]["request"]["interval_sec"]
        ) * 1000.0
        self._last_request_state = None
        self._request_pending = False
        self.received_avatar_versions = {}
        self.personalization_loop_state.window_size = int(
            self.personalization_config.window_size
        )
        self._load_personalization_profile()
        self.personalization_loop_state.active = True
        self.personalization_loop_state.reason = "always_active"

        self._placement_locked_until_ms = {
            request_type: 0.0
            for request_type in ("self", "peer", "personalization")
        }
        self._placement_status = {
            request_type: "unchanged"
            for request_type in ("self", "peer", "personalization")
        }

    def reset(self):
        self.resources = ResourceRuntimeState()
        self.placement = self._new_placement_state()
        self.sim_time_ms = 0.0
        self.self_loop_state = SelfLoopState(next_frame_at_ms=self.self_stream_ms)
        self.peer_loop_state = PeerLoopState()
        self.personalization_loop_state = PersonalizationLoopState()
        self.personalization_loop_state.active = True
        self.personalization_loop_state.reason = "always_active"
        self.personalization_loop_state.window_size = int(self.personalization_config.window_size)
        self._load_personalization_profile()
        self.reset_performance_window()
        self._self_outputs = []
        self._peer_stage_timing = self._new_peer_stage_timing()
        self._next_request_at_ms = float(self.cfg["placement"]["request"]["interval_sec"]) * 1000.0
        self._last_request_state = None
        self._request_pending = False
        self._placement_locked_until_ms = {
            request_type: 0.0
            for request_type in ("self", "peer", "personalization")
        }

    def set_expected_peer_ids(self, peer_ids):
        """Set peers that must appear in every telemetry window.

        Emulation reports zero FPS for a peer with no completed frame in a
        window.  Keeping the expected peer set prevents the simulator from
        silently dropping such peers from QoE aggregation.
        """
        self._expected_peer_ids = tuple(
            sorted(int(peer_id) for peer_id in peer_ids if int(peer_id) != self.client_id)
        )
        _, edge_rendering_peer_ids = self.placement.peer_loop
        self.placement.peer_loop = (
            list(self._expected_peer_ids),
            [
                peer_id
                for peer_id in edge_rendering_peer_ids
                if peer_id in self._expected_peer_ids
            ],
        )
        self._placement_status = {
            request_type: "unchanged"
            for request_type in ("self", "peer", "personalization")
        }

    def get_task_profile(self, task_name):
        if self.profile_manager is None:
            raise RuntimeError("profile_manager is required to load task profiles")
        return self.profile_manager.get_task_profile(
            node_id=self.node_id,
            task_name=task_name,
        )

    def instantaneous_resource_utilization(self):
        """Return a monitor-like utilization snapshot for currently active work.

        ``*_ratio`` is an accumulated demand/backlog signal.  It is therefore
        not interchangeable with the point-in-time utilization reported by
        the emulation resource monitor.  For observations, approximate the
        latter from the profiles of tasks that are active on this client.
        """
        cpu = gpu = ram = vram = 0.0
        for task_name in self.resources.active_tasks:
            runtime = self.get_task_profile(task_name).get("runtime_performance", {})
            cpu += float(runtime.get("avg_cpu_percent", 0.0))
            gpu += float(runtime.get("avg_gpu_percent", runtime.get("avg_gpu_util", 0.0)))
            ram += float(runtime.get("avg_ram_mb", 0.0))
            vram += float(runtime.get("avg_vram_mb", 0.0))
        return {
            "cpu_util": min(max(cpu / max(self.capacity.cpu_max_percent, 1e-6), 0.0), 1.0),
            "gpu_util": min(max(gpu / max(self.capacity.gpu_max_percent, 1e-6), 0.0), 1.0),
            "ram_util": min(max(ram / max(self.capacity.ram_mb, 1e-6), 0.0), 1.0),
            "vram_util": min(max(vram / max(self.capacity.vram_mb, 1e-6), 0.0), 1.0),
        }

    def update_bandwidth(self, bandwidth_mbps):
        """Update the current client-edge link capacity for this interval."""
        self.bandwidth = float(bandwidth_mbps)

    def execute_local_task(
        self,
        task_name,
        workload_count=1,
        latency_override_ms=None,
        start_time_ms=None,
    ):
        """Enqueue a locally executed task using this client's profile."""
        profile = self.get_task_profile(task_name)
        runtime = profile.get("runtime_performance", {})
        latency_ms = float(
            runtime.get("latency_mean_ms", 0.0)
            if latency_override_ms is None
            else latency_override_ms
        )
        latency_std_ms = float(runtime.get("latency_std_ms", 0.0))
        if (
            latency_override_ms is None
            and latency_std_ms > 0.0
            and self.rng is not None
        ):
            latency_ms = float(self.rng.normal(latency_ms, latency_std_ms))
        latency_ms = max(0.0, latency_ms)

        cpu_percent = float(
            runtime.get("avg_cpu_percent", 0.0)
        )
        gpu_percent = float(
            runtime.get(
                "avg_gpu_percent",
                runtime.get("avg_gpu_util", 0.0),
            )
        )
        ram_mb = float(runtime.get("avg_ram_mb", 0.0))
        vram_mb = float(runtime.get("avg_vram_mb", 0.0))
        workload_count = max(0, int(workload_count))
        total_latency_ms = 0.0
        is_gpu_task = gpu_percent > 0.0
        fitted_latency_ms = None
        if (
            latency_override_ms is None
            and is_gpu_task
            and self.profile_manager is not None
            and self.cfg["simulation"]["profile"]["contention"]["enabled"]
        ):
            contention_count = self._local_gpu_overlap_count(
                self.sim_time_ms if start_time_ms is None else start_time_ms,
                (task_name,),
            )
            fitted_latency_ms = self.profile_manager.get_contention_latency_ms(
                self.node_id,
                task_name,
                contention_count,
            )
        if fitted_latency_ms is not None:
            latency_ms = fitted_latency_ms
            fitted_std_ms = self.profile_manager.get_contention_latency_std_ms(
                self.node_id,
                task_name,
                contention_count,
            )
            if (
                (fitted_std_ms or 0.0) > 0.0
                and self.rng is not None
            ):
                latency_ms = float(self.rng.normal(latency_ms, fitted_std_ms))
        if is_gpu_task:
            multiplier = (
                1.0
                if fitted_latency_ms is not None
                else contention_multiplier(
                    self.cfg,
                    max(
                        self._local_gpu_overlap_count(
                            self.sim_time_ms if start_time_ms is None else start_time_ms,
                            (task_name,),
                        ),
                        1,
                    ),
                    task_count_coeff=self.contention_task_count_coeff,
                )
            )
        else:
            multiplier = 1.0
        for _ in range(workload_count):
            effective_latency_ms = max(0.0, latency_ms) * multiplier
            total_latency_ms += effective_latency_ms
            self.resources.cpu_demand_percent_ms += effective_latency_ms * cpu_percent
            self.resources.gpu_demand_percent_ms += effective_latency_ms * gpu_percent
            self.resources.ram_demand_mb_ms += effective_latency_ms * ram_mb
            self.resources.vram_demand_mb_ms += effective_latency_ms * vram_mb
            self.resources.active_tasks.add(task_name)
            if is_gpu_task:
                self.resources.active_gpu_tasks.add(task_name)
        self.resources.active_gpu_task_count = len(self.resources.active_gpu_tasks)
        if is_gpu_task and workload_count:
            total_latency_ms += self.client_process_overhead_ms
        return total_latency_ms

    def receive_peer_data(
        self,
        peer_id,
        data_type,
        frame_count=1,
        created_at_ms=None,
        arrival_at_ms=None,
        psnr=None,
    ):
        """Queue a motion input for the local rendering stage."""
        if frame_count < 0:
            raise ValueError("frame_count must be non-negative")
        for _ in range(int(frame_count)):
            item = {
                "peer_id": peer_id,
                "data_type": str(data_type),
                "created_at_ms": (
                    self.sim_time_ms
                    if created_at_ms is None
                    else float(created_at_ms)
                ),
                "arrival_ms": (
                    self.sim_time_ms
                    if arrival_at_ms is None
                    else float(arrival_at_ms)
                ),
                "psnr": None if psnr is None else float(psnr),
            }
            self._peer_stage_timing["received"] += 1
            # Edge rendering is complete when it reaches this client; it
            # must not enter the local peer worker.
            if str(data_type) == "render":
                self.record_peer_frame(
                    peer_id,
                    e2e_latency_ms=item["arrival_ms"] - item["created_at_ms"],
                    psnr=item.get("psnr"),
                )
                continue
            # Match the client peer scheduler: retain a bounded FIFO queue
            # for each source peer and schedule peers round-robin.
            pending = self.peer_loop_state.pending_by_peer.setdefault(
                peer_id, deque()
            )
            if len(pending) >= self.queue_maxsize:
                pending.popleft()
                self._peer_stage_timing["dropped"] += 1
            pending.append(item)
            if peer_id not in self.peer_loop_state.peer_order:
                self.peer_loop_state.peer_order.append(peer_id)

    def receive_avatar_sync(self, source_id, version, arrival_at_ms=None):
        """Record the latest avatar version received from another client."""
        source_id = int(source_id)
        version = int(version)
        previous = self.received_avatar_versions.get(source_id, -1)
        if version > previous:
            self.received_avatar_versions[source_id] = version
        return version > previous

    def avatar_psnr(self):
        """Return this client's current avatar quality from its QoE curve."""
        if self.qoe_curve is None:
            return None
        return float(
            self.qoe_curve.evaluate(
                self.personalization_loop_state.last_avatar_sync_iteration
            )
        )

    def advance_time(self, interval_ms=None):
        """Advance a standalone client through its local event timestamps."""
        elapsed_ms = float(
            self.timestep_ms if interval_ms is None else interval_ms
        )
        if elapsed_ms < 0.0:
            raise ValueError("interval_ms must be non-negative")
        end_time_ms = self.sim_time_ms + elapsed_ms
        while True:
            self.process_events()
            self.start_ready_work()
            next_ms = self.next_event_time_ms()
            if next_ms > end_time_ms + 1e-6:
                break
            self.sim_time_ms = max(self.sim_time_ms, next_ms)
        self._advance_resources(elapsed_ms)
        self.sim_time_ms = end_time_ms
        return self.workload_snapshot()

    def workload_snapshot(self):
        """Return counters without executing additional work."""
        personalization = self.personalization_context()
        avatar_sync_events = self.drain_avatar_sync_events()
        self_state = self.self_loop_state
        peer_state = self.peer_loop_state
        return {
            "self_frames_generated": self_state.generated,
            "self_frames_processed": self_state.processed,
            "self_frames_dropped": self_state.dropped,
            "self_frames_pending_edge": self_state.pending_edge,
            "peer_frames_processed": dict(peer_state.processed),
            "personalization": personalization,
            "avatar_sync_events": avatar_sync_events,
        }

    def next_event_time_ms(self):
        """Earliest capture, worker completion, or local input arrival."""
        times = [self.self_loop_state.next_frame_at_ms]
        for worker in (self.self_loop_state.landmark, self.self_loop_state.motion,
                       self.peer_loop_state.worker):
            if worker.current_frame is not None:
                times.append(worker.busy_until_ms)
        if self.peer_loop_state.worker.current_frame is None:
            times.extend(queue[0]["arrival_ms"]
                         for queue in self.peer_loop_state.pending_by_peer.values() if queue)
        pers = self.personalization_loop_state
        if pers.update_busy_until_ms is not None:
            times.append(pers.update_busy_until_ms)
        elif pers.active and not pers.migration_pending and self.placement.personalization[0]:
            if pers.pending_inputs and pers.frames_seen >= pers.window_size:
                times.append(pers.pending_inputs[0])
        return min(times)

    def process_events(self):
        """Finish due work and capture inputs; leave scheduling to a later phase."""
        now_ms = self.sim_time_ms
        self._complete_self_workers(now_ms)
        peer = self.peer_loop_state
        if peer.worker.current_frame is not None and peer.worker.busy_until_ms <= now_ms + 1e-6:
            item = peer.worker.current_frame
            peer.worker.current_frame = None
            peer.processed[item["peer_id"]] = peer.processed.get(item["peer_id"], 0) + 1
            self._peer_stage_timing["processed"] += 1
            self.record_peer_frame(item["peer_id"],
                                   e2e_latency_ms=peer.worker.busy_until_ms - item["created_at_ms"],
                                   psnr=item.get("psnr"))
        pers = self.personalization_loop_state
        if pers.update_busy_until_ms is not None and pers.update_busy_until_ms <= now_ms + 1e-6:
            pers.update_busy_until_ms = None
            pers.iteration += int(self.personalization_config.iterations_per_update)
            self.record_personalization_update(now_ms)
            self._maybe_sync_avatar("periodic")
        state = self.self_loop_state
        while state.next_frame_at_ms <= now_ms + 1e-6:
            self._submit_self_frame(state.next_frame_at_ms, state.next_frame_id)
            state.next_frame_id += 1
            state.generated += 1
            state.next_frame_at_ms += self.self_stream_ms

    def start_ready_work(self):
        """Start idle workers only after all inputs at this timestamp are routed."""
        now_ms = self.sim_time_ms
        state = self.self_loop_state
        if state.landmark.current_frame is None and state.landmark.pending_frames:
            frame_id, created_at_ms = state.landmark.pending_frames.popleft()
            self._start_landmark(frame_id, now_ms, created_at_ms)
        if state.motion.current_frame is None and state.motion.pending_frames:
            frame_id, created_at_ms = state.motion.pending_frames.popleft()
            self._start_motion(frame_id, now_ms, created_at_ms)
        self._advance_peer_loop(now_ms)
        self._start_personalization()

    def receive_personalization_input(self, arrival_at_ms):
        """Mirror the runtime's latest input queue after motion becomes available."""
        state = self.personalization_loop_state
        if not self.placement.personalization[0]:
            return
        state.frames_seen += 1
        if state.pending_inputs:
            state.pending_inputs.clear()
            state.updates_dropped += 1
        state.pending_inputs.append(float(arrival_at_ms))

    def _local_gpu_overlap_count(self, start_time_ms, starting_task_names):
        """Count client GPU workers overlapping a newly started task."""
        if not any(
            self._task_uses_gpu(task_name) for task_name in starting_task_names
        ):
            return 0

        start_time_ms = float(start_time_ms)
        count = 1  # include the worker being started
        candidates = (
            (self.self_loop_state.landmark, self.self_pipeline[:1]),
            (self.self_loop_state.motion, self.self_pipeline[1:2]),
            (self.peer_loop_state.worker, self.peer_pipeline),
        )
        for worker, task_names in candidates:
            if tuple(task_names) == tuple(starting_task_names):
                continue
            if worker.current_frame is not None:
                overlaps = worker.busy_until_ms > start_time_ms + 1e-6
            elif worker is self.peer_loop_state.worker:
                overlaps = any(
                    queue and queue[0]["arrival_ms"] <= start_time_ms + 1e-6
                    for queue in self.peer_loop_state.pending_by_peer.values()
                )
            else:
                overlaps = bool(worker.pending_frames)
            if overlaps and any(self._task_uses_gpu(task_name) for task_name in task_names):
                count += 1

        personalization_busy = self.personalization_loop_state.update_busy_until_ms
        if (
            "personalization" not in starting_task_names
            and ((personalization_busy is not None and float(personalization_busy) > start_time_ms + 1e-6)
                 or (personalization_busy is None and self._personalization_ready(start_time_ms)))
            and any(
                self._task_uses_gpu(task_name)
                for task_name in self.placement.personalization[0]
            )
        ):
            count += 1
        return count

    def _task_uses_gpu(self, task_name):
        profile = self.get_task_profile(task_name)
        runtime = profile.get("runtime_performance", {})
        return float(
            runtime.get("avg_gpu_percent", runtime.get("avg_gpu_util", 0.0))
        ) > 0.0

    def drain_self_outputs(self):
        outputs = self._self_outputs
        self._self_outputs = []
        return outputs

    def drain_avatar_sync_events(self):
        events = self.personalization_loop_state.avatar_sync_events
        self.personalization_loop_state.avatar_sync_events = []
        return events

    def _load_personalization_profile(self):
        if self.profile_manager is None:
            self.personalization_loop_state.update_latency_ms = float(
                self.cfg["simulation"]["timestep_ms"]
            )
            return
        profile = self.get_task_profile("personalization")
        metadata = profile.get("metadata", {})
        task_config = metadata.get("task_config", {})
        state = self.personalization_loop_state
        state.window_size = int(
            task_config.get("sliding_window_size", state.window_size)
        )
        profile_iter = int(task_config.get("profile_iter", 1))
        runtime = profile.get("runtime_performance", {})
        state.update_latency_ms = float(
            runtime.get(
                "latency_per_iteration_mean_ms",
                float(runtime.get("latency_mean_ms", self.cfg["simulation"]["timestep_ms"]))
                / max(profile_iter, 1),
            )
        )

    def _start_personalization(self):
        state = self.personalization_loop_state
        local_tasks, edge_tasks = self.placement.personalization
        if not state.active or state.migration_pending or edge_tasks or not local_tasks:
            return

        start_ms = self.sim_time_ms
        if not self._personalization_ready(start_ms):
            return
        state.pending_inputs.popleft()
        latency_ms = self.execute_local_task(
            "personalization",
            latency_override_ms=state.update_latency_ms,
            start_time_ms=start_ms,
        )
        state.update_busy_until_ms = start_ms + max(latency_ms, 1e-6)

    def _personalization_ready(self, now_ms):
        state = self.personalization_loop_state
        return (state.active and not state.migration_pending
                and bool(self.placement.personalization[0])
                and state.update_busy_until_ms is None
                and state.frames_seen >= state.window_size
                and bool(state.pending_inputs)
                and state.pending_inputs[0] <= now_ms + 1e-6)

    def prepare_personalization_offload(self, self_output):
        """Create one Edge personalization update when its frame window is ready."""
        state = self.personalization_loop_state
        _, edge_tasks = self.placement.personalization
        if not state.active or state.migration_pending or not edge_tasks or state.edge_update_pending:
            return None

        state.frames_seen += 1
        if state.frames_seen < state.window_size:
            return None

        state.edge_update_pending = True
        return {
            "client_id": self.client_id,
            "task_names": tuple(edge_tasks),
            "frame_id": self_output.get("frame_id"),
            "created_at_ms": self_output.get("created_at_ms", self.sim_time_ms),
            "ready_at_ms": self_output.get("ready_at_ms", self.sim_time_ms),
            "source_at_edge": bool(self_output.get("at_edge")),
        }

    def begin_personalization_migration(self):
        """Pause updates until the personalization state reaches its new owner."""
        self.personalization_loop_state.migration_pending = True

    def complete_personalization_migration(self):
        """Resume updates after a local/Edge personalization state transfer."""
        self.personalization_loop_state.migration_pending = False

    def complete_personalization_offload(self, now_ms=None):
        """Commit one completed Edge personalization update."""
        state = self.personalization_loop_state
        state.edge_update_pending = False
        state.iteration += int(self.personalization_config.iterations_per_update)
        self.record_personalization_update(now_ms)
        self._maybe_sync_avatar("periodic")

    def _maybe_sync_avatar(self, reason):
        state = self.personalization_loop_state
        interval_ms = max(
            float(self.cfg["runtime"]["avatar_sync_interval_sec"]) * 1000.0,
            0.0,
        )
        if interval_ms <= 0.0:
            return
        if (
            state.last_avatar_sync_at_ms is not None
            and self.sim_time_ms - float(state.last_avatar_sync_at_ms) < interval_ms
        ):
            return
        if state.iteration <= state.last_avatar_sync_iteration:
            return
        self._queue_avatar_sync(reason)

    def _queue_avatar_sync(self, reason):
        state = self.personalization_loop_state
        if state.iteration == state.last_avatar_sync_iteration:
            return
        state.avatar_sync_events.append(
            {
                "client_id": self.client_id,
                "iteration": state.iteration,
                "reason": reason,
                "source_at_edge": bool(self.placement.personalization[1]),
                "created_at_ms": self.sim_time_ms,
            }
        )
        state.last_avatar_sync_iteration = state.iteration
        state.last_avatar_sync_at_ms = self.sim_time_ms

    def generate_placement_request(self, now_ms=None):
        """Create this client's periodic or state-change request."""
        now_ms = self.sim_time_ms if now_ms is None else float(now_ms)
        current = self._request_state()
        if self._last_request_state is None:
            self._last_request_state = current
        if self._request_pending:
            return None

        periodic = now_ms >= self._next_request_at_ms
        changed = self._request_state_changed(self._last_request_state, current)
        if not periodic and not changed:
            return None

        self._request_pending = True
        self._next_request_at_ms = (
            now_ms + float(self.cfg["placement"]["request"]["interval_sec"]) * 1000.0
        )
        self._last_request_state = current
        return {
            "client_idx": self.client_id,
            "request_type": "joint",
            "pipeline_tasks": list(
                self.self_pipeline + self.peer_pipeline + self.personalization_task
            ),
            "requested_tasks": list(
                self.self_pipeline + self.peer_pipeline + self.personalization_task
            ),
            "created_at_ms": now_ms,
            "reason": "periodic" if periodic else "state_change",
        }

    def mark_request_consumed(self):
        self._request_pending = False

    def _request_state(self):
        performance = self.performance_snapshot()
        utilization = self.instantaneous_resource_utilization()
        peer_latencies = list(performance["peer_e2e_latency_ms"].values())
        peer_psnr = list(performance["peer_psnr"].values())
        return {
            "cpu_util": utilization["cpu_util"] * 100.0,
            "ram_util": utilization["ram_util"] * 100.0,
            "vram_util": utilization["vram_util"] * 100.0,
            "gpu_util": utilization["gpu_util"] * 100.0,
            "self_fps": performance["self_fps"],
            "generated_frames": float(self.self_loop_state.generated),
            "dropped_frames": float(self.self_loop_state.dropped),
            "peer_latency_ms": max(peer_latencies, default=0.0),
            "peer_psnr": min(peer_psnr, default=0.0),
        }

    def _request_state_changed(self, previous, current):
        performance_drop_cfg = self.cfg["placement"]["request"]["on_performance_drop"]
        if not performance_drop_cfg["enabled"]:
            return False
        for key in ("cpu_util", "ram_util", "vram_util", "gpu_util"):
            if abs(current[key] - previous[key]) >= float(
                performance_drop_cfg["thres_resource_delta_percent"]
            ):
                return True
        previous_fps = float(previous["self_fps"])
        if previous_fps > 0.0 and (
            previous_fps - float(current["self_fps"])
            >= previous_fps * float(performance_drop_cfg["thres_fps_drop_ratio"])
        ):
            return True
        if (
            current["peer_latency_ms"] - previous["peer_latency_ms"]
            >= float(performance_drop_cfg["thres_latency_delta_ms"])
        ):
            return True
        if (
            previous["peer_psnr"] > 0.0
            and previous["peer_psnr"] - current["peer_psnr"]
            >= float(performance_drop_cfg["thres_psnr_drop_db"])
        ):
            return True
        generated_delta = max(
            0.0,
            current["generated_frames"] - previous["generated_frames"],
        )
        dropped_delta = max(
            0.0,
            current["dropped_frames"] - previous["dropped_frames"],
        )
        drop_ratio = dropped_delta / generated_delta if generated_delta else 0.0
        return drop_ratio >= float(performance_drop_cfg["thres_fps_drop_ratio"])

    def record_personalization_update(self, now_ms=None):
        state = self.personalization_loop_state
        state.last_update_at_ms = (
            self.sim_time_ms if now_ms is None else float(now_ms)
        )

    def personalization_context(self):
        state = self.personalization_loop_state
        return {
            "active": state.active,
            "window_size": state.window_size,
            "offload_tasks": list(self.placement.personalization[1]),
            "target_edge_count": len(self.placement.personalization[1]),
            "options": {
                "iterations_per_update": int(
                    self.personalization_config.iterations_per_update
                ),
            },
            "personalization_iteration": state.iteration,
            "personalization_update_busy": state.update_busy_until_ms is not None,
            "personalization_migration_pending": state.migration_pending,
            "personalization_updates_dropped": state.updates_dropped,
            "last_avatar_sync_iteration": state.last_avatar_sync_iteration,
            "last_update_at_ms": state.last_update_at_ms,
            "last_reason": state.reason,
        }

    def _submit_self_frame(self, frame_time_ms, frame_id):
        state = self.self_loop_state
        local_tasks, edge_tasks = self.placement.self_loop
        if "landmark" not in local_tasks:
            state.pending_edge += 1
            state.processed += 1
            self.record_self_frame()
            self._self_outputs.append(
                {
                    "source_id": self.client_id,
                    "frame_id": frame_id,
                    "created_at_ms": frame_time_ms,
                    "ready_at_ms": frame_time_ms,
                    "at_edge": True,
                    "task_names": tuple(edge_tasks),
                }
            )
            return
        pending = state.landmark.pending_frames
        if len(pending) >= self.queue_maxsize:
            pending.popleft()
            state.dropped += 1
        pending.append((frame_id, frame_time_ms))

    def _complete_self_workers(self, now_ms):
        state = self.self_loop_state
        local_tasks, _ = self.placement.self_loop
        if (
            state.motion.current_frame is not None
            and state.motion.busy_until_ms <= now_ms
        ):
            frame_id = state.motion.current_frame
            created_at_ms = state.motion_created_at_ms
            state.motion.current_frame = None
            state.processed += 1
            self.record_self_frame()
            self._self_outputs.append(
                {
                    "source_id": self.client_id,
                    "frame_id": frame_id,
                    "created_at_ms": created_at_ms,
                    "ready_at_ms": now_ms,
                    "at_edge": False,
                    "task_names": (),
                }
            )
            self.receive_personalization_input(now_ms)

        if (
            state.landmark.current_frame is not None
            and state.landmark.busy_until_ms <= now_ms
        ):
            frame_id = state.landmark.current_frame
            created_at_ms = state.landmark_created_at_ms
            state.landmark.current_frame = None
            if "motion" not in local_tasks:
                state.pending_edge += 1
                state.processed += 1
                self.record_self_frame()
                self._self_outputs.append(
                    {
                        "source_id": self.client_id,
                        "frame_id": frame_id,
                        "created_at_ms": created_at_ms,
                        "ready_at_ms": now_ms,
                        "at_edge": True,
                        "task_names": tuple(self.placement.self_loop[1]),
                    }
                )
            else:
                pending = state.motion.pending_frames
                if len(pending) >= self.queue_maxsize:
                    pending.popleft()
                    state.dropped += 1
                pending.append((frame_id, created_at_ms))

    def _start_landmark(self, frame_id, start_time_ms, created_at_ms=None):
        latency_ms = self.execute_local_task("landmark", start_time_ms=start_time_ms)
        state = self.self_loop_state
        state.landmark.current_frame = frame_id
        state.landmark_created_at_ms = (
            start_time_ms if created_at_ms is None else created_at_ms
        )
        state.landmark.busy_until_ms = start_time_ms + latency_ms

    def _start_motion(self, frame_id, start_time_ms, created_at_ms):
        latency_ms = self.execute_local_task("motion", start_time_ms=start_time_ms)
        self.self_loop_state.motion.current_frame = frame_id
        self.self_loop_state.motion_created_at_ms = created_at_ms
        self.self_loop_state.motion.busy_until_ms = start_time_ms + latency_ms

    def _advance_peer_loop(self, end_time_ms):
        state = self.peer_loop_state
        cursor_ms = self.sim_time_ms
        while True:
            if state.worker.current_frame is not None:
                if state.worker.busy_until_ms > end_time_ms:
                    return
                item = state.worker.current_frame
                state.worker.current_frame = None
                peer_id = item["peer_id"]
                state.processed[peer_id] = state.processed.get(peer_id, 0) + 1
                self._peer_stage_timing["processed"] += 1
                self.record_peer_frame(
                    peer_id,
                    e2e_latency_ms=(
                        state.worker.busy_until_ms - item["created_at_ms"]
                    ),
                    psnr=item.get("psnr"),
                )
                cursor_ms = state.worker.busy_until_ms
            item = self._next_ready_peer_item(end_time_ms, state)
            if item is None:
                return
            if item["data_type"] == "render":
                peer_id = item["peer_id"]
                state.processed[peer_id] = state.processed.get(peer_id, 0) + 1
                self.record_peer_frame(
                    peer_id,
                    e2e_latency_ms=(
                        item["arrival_ms"] - item["created_at_ms"]
                    ),
                    psnr=item.get("psnr"),
                )
                continue
            start_ms = max(cursor_ms, item["arrival_ms"])
            latency_ms = self._execute_local_pipeline(
                self.peer_pipeline,
                start_time_ms=start_ms,
            )
            self._peer_stage_timing["queue_ms"] += max(
                start_ms - item["arrival_ms"], 0.0
            )
            self._peer_stage_timing["compute_ms"] += latency_ms
            self._peer_stage_timing["started"] += 1
            state.worker.current_frame = item
            state.worker.busy_until_ms = start_ms + latency_ms
            cursor_ms = start_ms

    @staticmethod
    def _next_ready_peer_item(end_time_ms, state):
        """Pop one ready peer in round-robin order without head-of-line blocking."""
        for _ in range(len(state.peer_order)):
            peer_id = state.peer_order.popleft()
            pending = state.pending_by_peer.get(peer_id)
            if not pending:
                continue
            item = pending[0]
            if item["arrival_ms"] > end_time_ms:
                state.peer_order.append(peer_id)
                continue
            pending.popleft()
            if pending:
                state.peer_order.append(peer_id)
            else:
                state.pending_by_peer.pop(peer_id, None)
            return item
        return None

    def _execute_local_pipeline(self, tasks, start_time_ms=None):
        return sum(
            self.execute_local_task(task_name, start_time_ms=start_time_ms)
            for task_name in tasks
        )

    @staticmethod
    def _new_peer_stage_timing():
        return {
            "queue_ms": 0.0,
            "compute_ms": 0.0,
            "started": 0,
            "processed": 0,
            "received": 0,
            "dropped": 0,
        }

    def peer_stage_timing(self, reset=True):
        raw = self._peer_stage_timing
        started = int(raw["started"])
        result = {
            "queue_ms": float(raw["queue_ms"]) / started if started else 0.0,
            "compute_ms": float(raw["compute_ms"]) / started if started else 0.0,
            "started": started,
            "processed": int(raw["processed"]),
            "received": int(raw["received"]),
            "dropped": int(raw["dropped"]),
        }
        if reset:
            self._peer_stage_timing = self._new_peer_stage_timing()
        return result

    def _advance_resources(self, elapsed_ms):
        resources = self.resources
        resources.cpu_ratio = self._ratio(
            resources.cpu_demand_percent_ms,
            self.capacity.cpu_max_percent * elapsed_ms,
        )
        resources.gpu_ratio = self._ratio(
            resources.gpu_demand_percent_ms,
            self.capacity.gpu_max_percent * elapsed_ms,
        )
        resources.current_ram_mb = resources.ram_demand_mb_ms / max(elapsed_ms, 1e-6)
        resources.current_vram_mb = resources.vram_demand_mb_ms / max(elapsed_ms, 1e-6)
        resources.ram_ratio = self._ratio(
            resources.current_ram_mb,
            self.capacity.ram_mb,
        )
        resources.vram_ratio = self._ratio(
            resources.current_vram_mb,
            self.capacity.vram_mb,
        )

        resources.cpu_demand_percent_ms = max(
            0.0,
            resources.cpu_demand_percent_ms
            - self.capacity.cpu_max_percent * elapsed_ms,
        )
        resources.gpu_demand_percent_ms = max(
            0.0,
            resources.gpu_demand_percent_ms
            - self.capacity.gpu_max_percent * elapsed_ms,
        )
        resources.ram_demand_mb_ms = max(
            0.0,
            resources.ram_demand_mb_ms - self.capacity.ram_mb * elapsed_ms,
        )
        resources.vram_demand_mb_ms = max(
            0.0,
            resources.vram_demand_mb_ms - self.capacity.vram_mb * elapsed_ms,
        )
        if (
            resources.cpu_demand_percent_ms == 0.0
            and resources.gpu_demand_percent_ms == 0.0
            and resources.ram_demand_mb_ms == 0.0
            and resources.vram_demand_mb_ms == 0.0
        ):
            resources.active_tasks.clear()
            resources.active_gpu_tasks.clear()
            resources.active_gpu_task_count = 0

    @staticmethod
    def _ratio(value, capacity):
        if capacity <= 0.0:
            return 0.0
        return float(value / capacity)

    def _new_placement_state(self):
        return PlacementState.initial(
            self_tasks=self.self_pipeline,
            rendering_peer_ids=self._expected_peer_ids,
            personalization_tasks=self.personalization_task,
        )

    def apply_placement_action(self, request_type, action):
        """Apply a 0/1/2 reduce/keep/expand action to one processing loop.

        Self-loop offloading grows from the end of the pipeline. Peer-loop
        offloading grows from the beginning. Personalization is either local
        or fully offloaded to the edge.
        """
        if request_type not in ("self", "peer", "personalization"):
            raise ValueError(f"unknown request type: {request_type}")
        action = int(action)
        if action not in (0, 1, 2):
            raise ValueError(f"placement action must be 0, 1, or 2: {action}")

        if request_type == "personalization":
            changed = bool(action == 2 and self.placement.personalization[0]) or bool(
                action == 0 and self.placement.personalization[1]
            )
            self._move_personalization(action)
            if changed:
                self._start_placement_cooldown(request_type)
                self._placement_status[request_type] = "cooldown_started"
            else:
                self._placement_status[request_type] = "unchanged"
            return self.get_placement(request_type)

        placement = (
            self.placement.self_loop
            if request_type == "self"
            else self.placement.peer_loop
        )
        if request_type == "peer":
            changed = bool(action == 2 and len(placement[1]) < len(placement[0])) or bool(
                action == 0 and placement[1]
            )
        else:
            changed = bool(action == 2 and placement[0]) or bool(
                action == 0 and placement[1]
            )
        self._move_loop_task(placement, action, request_type)
        if changed:
            self._start_placement_cooldown(request_type)
            self._placement_status[request_type] = "cooldown_started"
        else:
            self._placement_status[request_type] = "unchanged"
        return self.get_placement(request_type)

    def is_placement_locked(self, request_type):
        return self.sim_time_ms < self._placement_locked_until_ms[request_type]

    def placement_status(self, request_type):
        return self._placement_status[request_type]

    def _start_placement_cooldown(self, request_type):
        cooldown_ms = max(
            float(self.cfg["placement"]["cooldown_sec"]), 0.0
        ) * 1000.0
        self._placement_locked_until_ms[request_type] = (
            self.sim_time_ms + cooldown_ms
        )

    def get_placement(self, request_type=None):
        """Return local/Edge tasks, or all/Edge rendering peer IDs for peer."""
        placements = {
            "self": self.placement.self_loop,
            "peer": self.placement.peer_loop,
            "personalization": self.placement.personalization,
        }
        return placements if request_type is None else placements[request_type]

    @staticmethod
    def _move_loop_task(placement, action, request_type):
        candidate_items, edge_items = placement
        if request_type == "peer":
            if action == 2 and len(edge_items) < len(candidate_items):
                edge_items.append(candidate_items[len(edge_items)])
            elif action == 0 and edge_items:
                edge_items.pop()
            return
        if action == 2:
            if not candidate_items:
                return
            edge_items.insert(0, candidate_items.pop())
        elif action == 0 and edge_items:
            candidate_items.append(edge_items.pop(0))

    def _move_personalization(self, action):
        client_tasks, edge_tasks = self.placement.personalization
        if action == 2 and client_tasks:
            edge_tasks.append(client_tasks.pop(0))
        elif action == 0 and edge_tasks:
            client_tasks.append(edge_tasks.pop())

    def record_self_frame(self):
        """Record one completed locally generated frame."""
        self._self_window_completed += 1

    def record_peer_frame(
        self,
        peer_id,
        e2e_latency_ms=None,
        psnr=None,
    ):
        """Record one rendered frame received from a peer."""
        metrics = self._peer_window.setdefault(
            peer_id,
            {
                "completed": 0,
                "e2e_sum": 0.0,
                "e2e_count": 0,
                "psnr_sum": 0.0,
                "psnr_count": 0,
            },
        )
        metrics["completed"] += 1
        if e2e_latency_ms is not None:
            metrics["e2e_sum"] += float(e2e_latency_ms)
            metrics["e2e_count"] += 1
        if psnr is not None:
            metrics["psnr_sum"] += float(psnr)
            metrics["psnr_count"] += 1

    def performance_snapshot(self, window_sec=None):
        """Return current one-second performance averages without resetting."""
        elapsed = max(float(window_sec or self.performance_window_sec), 1e-6)
        self.performance.self_fps = self._self_window_completed / elapsed
        peer_ids = set(self._expected_peer_ids) | set(self._peer_window)
        self.performance.peer_fps = {
            peer_id: self._peer_window.get(peer_id, {}).get("completed", 0) / elapsed
            for peer_id in peer_ids
        }
        peer_rendering_sample_count = {
            peer_id: self._peer_window.get(peer_id, {}).get("completed", 0)
            for peer_id in peer_ids
        }
        self.performance.peer_e2e_latency_ms = {
            peer_id: self._peer_window.get(peer_id, {}).get("e2e_sum", 0.0)
            / self._peer_window.get(peer_id, {}).get("e2e_count", 1)
            if self._peer_window.get(peer_id, {}).get("e2e_count", 0)
            else 0.0
            for peer_id in peer_ids
        }
        peer_latency_sample_count = {
            peer_id: self._peer_window.get(peer_id, {}).get("e2e_count", 0)
            for peer_id in peer_ids
        }
        self.performance.peer_psnr = {
            peer_id: self._peer_window.get(peer_id, {}).get("psnr_sum", 0.0)
            / self._peer_window.get(peer_id, {}).get("psnr_count", 1)
            if self._peer_window.get(peer_id, {}).get("psnr_count", 0)
            else 0.0
            for peer_id in peer_ids
        }
        peer_psnr_sample_count = {
            peer_id: self._peer_window.get(peer_id, {}).get("psnr_count", 0)
            for peer_id in peer_ids
        }
        return {
            "self_fps": self.performance.self_fps,
            "peer_fps": dict(self.performance.peer_fps),
            "peer_rendering_sample_count": peer_rendering_sample_count,
            "peer_e2e_latency_ms": dict(self.performance.peer_e2e_latency_ms),
            "peer_latency_sample_count": peer_latency_sample_count,
            "peer_psnr": dict(self.performance.peer_psnr),
            "peer_psnr_sample_count": peer_psnr_sample_count,
            "window_sec": elapsed,
        }

    def reset_performance_window(self):
        self._self_window_completed = 0
        self._peer_window = {}
