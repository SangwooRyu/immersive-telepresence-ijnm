"""Edge worker and network simulation."""

from collections import deque
import math

try:
    from .state import (
        EdgeTask,
        EdgeTransfer,
        EdgeWorkerState,
        NodeCapacity,
        ResourceRuntimeState,
    )
    from .latency_model import contention_multiplier
except ImportError:
    from state import (
        EdgeTask,
        EdgeTransfer,
        EdgeWorkerState,
        NodeCapacity,
        ResourceRuntimeState,
    )
    from latency_model import contention_multiplier



class EdgeServer:
    """Edge node with independent workers and network transfers."""

    def __init__(self, cfg=None, profile_manager=None, rng=None):
        if cfg is None:
            raise ValueError("EdgeServer requires a config")
        self.cfg = cfg
        self.profile_manager = profile_manager
        simulation_cfg = self.cfg.get("simulation", {})
        self.edge_result_time_multiplier = float(simulation_cfg.get("edge_result_time_multiplier", 2.0))
        if not math.isfinite(self.edge_result_time_multiplier) or self.edge_result_time_multiplier < 1.0:
            raise ValueError("simulation.edge_result_time_multiplier must be finite and at least 1")
        self.queue_maxsize = int(self.cfg["queues"]["maxsize"])
        if self.queue_maxsize <= 0:
            raise ValueError("queues.maxsize must be greater than zero")
        self.edge_process_overhead_ms = max(
            0.0,
            float(simulation_cfg.get("edge_process_overhead_ms", 0.0)),
        )
        self.edge_lane_overhead_ms = {
            "self": self._configured_lane_overhead("edge_self_process_overhead_ms"),
            "peer": self._configured_lane_overhead("edge_peer_process_overhead_ms"),
            "personalization": self._configured_lane_overhead(
                "edge_personalization_process_overhead_ms"
            ),
        }
        self.contention_task_count_coeff = (
            profile_manager.get_contention_task_count_coeff(
                node_id=0,
                default=None,
            )
            if profile_manager is not None
            else None
        )
        self.rng = rng
        if profile_manager is None:
            raise ValueError("EdgeServer requires a ProfileManager")
        capacity = profile_manager.get_resource_capacity(node_id=0)
        self.capacity = NodeCapacity(**capacity)
        self.edge_one_way_delay_ms = profile_manager.get_edge_one_way_delay_ms(
            node_id=0,
        )
        self.resources = ResourceRuntimeState()
        self.sim_time_ms = 0.0
        self.workers = {}
        self.clients = {}
        self.pending_transfers = []
        self.uplink_free_at_ms = {}
        self.downlink_free_at_ms = {}
        # Client -> Edge real-time uplinks keep one transfer in flight and
        # the configured number of newest pending frames.  This is separate from the Edge worker
        # queue: a frame can be replaced before it reaches the Edge.
        self.client_edge_inflight = {}
        self.client_edge_pending = {}
        # Peer render delivery mirrors the emulation path: one result may be
        # in flight and queues.maxsize newest results may wait behind it.
        self.pending_peer_deliveries = {}
        self.peer_delivery_inflight = {}
        self.completed_tasks = []
        # Real-time frame lanes keep a configured latest-frame backlog behind the
        # currently running task.  This mirrors the emulation edge queue:
        # stale peer/self frames are replaced by the newest frame.
        self.coalesced_tasks = 0
        self.coalesced_delivery_tasks = 0
        self.coalesced_tasks_by_lane = {}
        self.coalesced_delivery_by_lane = {}
        self.avatar_versions = {}
        self._network_events = []
        self._network_usage_mbit = {
            "uplink": {},
            "downlink": {},
        }
        self._timing_window = {}
        self._workload_window = {}

    def reset(self):
        self.resources = ResourceRuntimeState()
        self.sim_time_ms = 0.0
        self.workers = {}
        self.pending_transfers = []
        self.uplink_free_at_ms = {}
        self.downlink_free_at_ms = {}
        self.client_edge_inflight = {}
        self.client_edge_pending = {}
        self.pending_peer_deliveries = {}
        self.peer_delivery_inflight = {}
        self.completed_tasks = []
        self.coalesced_tasks = 0
        self.coalesced_delivery_tasks = 0
        self.coalesced_tasks_by_lane = {}
        self.coalesced_delivery_by_lane = {}
        self.avatar_versions = {}
        self._network_events = []
        self._network_usage_mbit = {"uplink": {}, "downlink": {}}
        self._timing_window = {}
        self._workload_window = {}

    def register_client(self, client):
        self.clients[int(client.client_id)] = client

    def get_task_profile(self, task_name):
        if self.profile_manager is None:
            raise RuntimeError("profile_manager is required to load task profiles")
        return self.profile_manager.get_task_profile(node_id=0, task_name=task_name)

    def instantaneous_resource_utilization(self):
        """Return a monitor-like snapshot for tasks currently executing."""
        cpu = gpu = ram = vram = 0.0
        for worker in self.workers.values():
            if worker.current_task is None:
                continue
            for task_name in worker.current_task.task_names:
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

    def submit_task(
        self,
        client_id,
        lane,
        task_names,
        source_id=None,
        target_id=None,
        data_type="result",
        payload_mbit=0.0,
        frame_id=None,
        created_at_ms=None,
        ready_at_ms=None,
        source_at_edge=False,
        input_payload_mbit=None,
    ):
        """Submit work to the lane/participant-specific Edge worker."""
        task_names = tuple(task_names)
        if not task_names:
            raise ValueError("task_names must not be empty")
        created_at_ms = (
            self.sim_time_ms
            if created_at_ms is None
            else float(created_at_ms)
        )
        ready_at_ms = (
            created_at_ms if ready_at_ms is None else float(ready_at_ms)
        )
        input_payload_mbit = (
            payload_mbit
            if input_payload_mbit is None
            else float(input_payload_mbit)
        )
        arrival_at_ms = ready_at_ms
        worker_key = self._worker_key(client_id, lane, source_id)
        worker = self.workers.setdefault(worker_key, EdgeWorkerState())
        task = EdgeTask(
            client_id=int(client_id),
            lane=str(lane),
            task_names=task_names,
            source_id=source_id,
            target_id=target_id,
            data_type=str(data_type),
            payload_mbit=float(payload_mbit),
            input_payload_mbit=input_payload_mbit,
            arrival_at_ms=arrival_at_ms,
            ready_at_ms=ready_at_ms,
            frame_id=frame_id,
            created_at_ms=created_at_ms,
        )
        workload = self._workload_window.setdefault(
            str(lane), self._new_workload_entry()
        )
        workload["submitted"] += 1

        # Model the latest-only client-side offload sender.  The task is not
        # inserted into the Edge worker until its uplink transfer completes.
        # Personalization uses a latest-only sender in emulation as well,
        # although its Edge worker itself remains FIFO.
        if (
            source_id is not None
            and not source_at_edge
            and self._is_latest_uplink_lane(lane)
        ):
            uplink_key = self._uplink_key(task)
            if uplink_key in self.client_edge_inflight:
                pending = self.client_edge_pending.setdefault(uplink_key, deque())
                if len(pending) >= self.queue_maxsize:
                    pending.popleft()
                    workload["coalesced"] += 1
                    lane_name = str(lane)
                    self.coalesced_tasks_by_lane[lane_name] = (
                        self.coalesced_tasks_by_lane.get(lane_name, 0) + 1
                    )
                    self.coalesced_tasks += 1
                pending.append(task)
                return worker_key
            arrival_at_ms = self._reserve_link(
                "uplink", source_id, input_payload_mbit, ready_at_ms
            )
            task.arrival_at_ms = arrival_at_ms
            self.client_edge_inflight[uplink_key] = task
            self._network_events.append(
                (arrival_at_ms, "uplink", int(source_id), float(input_payload_mbit))
            )
            return worker_key

        if source_id is not None and not source_at_edge:
            task.arrival_at_ms = self._reserve_link(
                "uplink", source_id, input_payload_mbit, ready_at_ms
            )
        self._enqueue_worker_task(worker, task)
        return worker_key

    def _enqueue_worker_task(self, worker, task):
        """Append a task with the configured latest-frame backlog limit."""
        if not self._is_latest_frame_lane(task.lane):
            worker.pending.append(task)
            return

        if task.lane == "peer":
            matching = [
                index
                for index, pending in enumerate(worker.pending)
                if pending.source_id == task.source_id
            ]
        else:
            matching = list(range(len(worker.pending)))

        if len(matching) < self.queue_maxsize:
            worker.pending.append(task)
            return

        del worker.pending[matching[0]]
        worker.pending.append(task)
        self.coalesced_tasks += 1
        lane_name = str(task.lane)
        self.coalesced_tasks_by_lane[lane_name] = (
            self.coalesced_tasks_by_lane.get(lane_name, 0) + 1
        )
        workload = self._workload_window.setdefault(
            lane_name, self._new_workload_entry()
        )
        workload["coalesced"] += 1

    @staticmethod
    def _uplink_key(task):
        """Identify one real-time client-to-Edge sender stream."""
        if task.lane == "peer":
            return str(task.lane), int(task.client_id), int(task.source_id)
        return str(task.lane), int(task.client_id)

    @staticmethod
    def _is_latest_uplink_lane(lane):
        return str(lane) in {"self", "peer", "personalization"}

    def _advance_client_edge_uplinks(self, end_time_ms):
        """Admit completed uplinks and start their newest pending frame."""
        completed = []
        for key, task in list(self.client_edge_inflight.items()):
            if task.arrival_at_ms <= end_time_ms + 1e-6:
                completed.append((key, task))

        for key, task in completed:
            self.client_edge_inflight.pop(key, None)
            worker_key = self._worker_key(task.client_id, task.lane, task.source_id)
            worker = self.workers.setdefault(worker_key, EdgeWorkerState())
            self._enqueue_worker_task(worker, task)

            pending = self.client_edge_pending.get(key)
            if pending:
                next_task = pending.popleft()
                if not pending:
                    del self.client_edge_pending[key]
                arrival_at_ms = self._reserve_link(
                    "uplink", next_task.source_id, next_task.input_payload_mbit,
                    max(task.arrival_at_ms, next_task.ready_at_ms),
                )
                next_task.arrival_at_ms = arrival_at_ms
                self.client_edge_inflight[key] = next_task
                self._network_events.append(
                    (
                        arrival_at_ms,
                        "uplink",
                        int(next_task.source_id),
                        float(next_task.input_payload_mbit),
                    )
                )

    def submit_data(
        self,
        source_id,
        target_id,
        data_type,
        frame_id=None,
        created_at_ms=None,
        payload_mbit=0.0,
        source_at_edge=False,
        ready_at_ms=None,
    ):
        """Schedule a client-edge-client transfer without edge computation."""
        created_at_ms = self.sim_time_ms if created_at_ms is None else float(created_at_ms)
        ready_at_ms = (
            created_at_ms if ready_at_ms is None else float(ready_at_ms)
        )
        if not source_at_edge:
            arrival_at_ms = self._reserve_link("uplink", source_id, payload_mbit, ready_at_ms)
            self._network_events.append(
                (arrival_at_ms, "uplink", int(source_id), float(payload_mbit))
            )
            # Reserve the second hop only when the first hop arrives. Future
            # downlinks must not jump ahead of traffic ready in the meantime.
            transfer_type = f"relay_upload:{data_type}"
        else:
            arrival_at_ms = self._reserve_link("downlink", target_id, payload_mbit, ready_at_ms)
            transfer_type = str(data_type)
        self.pending_transfers.append(
            EdgeTransfer(
                target_id=int(target_id), source_id=source_id,
                data_type=transfer_type, frame_id=frame_id,
                created_at_ms=created_at_ms, deliver_at_ms=arrival_at_ms,
                payload_mbit=float(payload_mbit),
            )
        )

    def get_network_throughput(self, window_sec):
        """Return and clear per-client uplink/downlink Mbps for a window."""
        window_sec = max(float(window_sec), 1e-6)
        result = {"uplink_mbps": {}, "downlink_mbps": {}}
        for direction in ("uplink", "downlink"):
            result[f"{direction}_mbps"] = {
                int(client_id): float(payload_mbit) / window_sec
                for client_id, payload_mbit in self._network_usage_mbit[direction].items()
            }
        self._network_usage_mbit = {"uplink": {}, "downlink": {}}
        return result

    def _collect_network_events(self, end_time_ms):
        pending = []
        for event_time_ms, direction, client_id, payload_mbit in self._network_events:
            if event_time_ms <= end_time_ms + 1e-6:
                usage = self._network_usage_mbit[direction]
                usage[client_id] = usage.get(client_id, 0.0) + payload_mbit
            else:
                pending.append((event_time_ms, direction, client_id, payload_mbit))
        self._network_events = pending

    def submit_avatar_sync(
        self, source_id, version, created_at_ms=None, payload_mbit=0.0,
        source_at_edge=False,
    ):
        """Publish at Session, uploading only avatars trained on a client."""
        created_at_ms = self.sim_time_ms if created_at_ms is None else float(created_at_ms)
        arrival_at_ms = created_at_ms
        if not source_at_edge:
            arrival_at_ms = self._reserve_link("uplink", source_id, payload_mbit, created_at_ms)
            self._network_events.append(
                (arrival_at_ms, "uplink", int(source_id), float(payload_mbit))
            )
        self.pending_transfers.append(
            EdgeTransfer(
                target_id=-1,
                source_id=int(source_id),
                data_type="avatar_sync_upload",
                frame_id=int(version),
                created_at_ms=created_at_ms,
                deliver_at_ms=arrival_at_ms,
                payload_mbit=float(payload_mbit),
            )
        )

    def submit_personalization_state_transfer(
        self, client_id, to_edge, created_at_ms=None, payload_mbit=0.0
    ):
        """Transfer one owner's personalization state between client and Edge."""
        client_id = int(client_id)
        created_at_ms = self.sim_time_ms if created_at_ms is None else float(created_at_ms)
        direction = "uplink" if to_edge else "downlink"
        deliver_at_ms = self._reserve_link(direction, client_id, payload_mbit, created_at_ms)
        self._network_events.append(
            (deliver_at_ms, direction, client_id, float(payload_mbit))
        )
        self.pending_transfers.append(
            EdgeTransfer(
                target_id=client_id,
                source_id=client_id,
                data_type="personalization_state_to_edge" if to_edge else "personalization_state_to_client",
                frame_id=None,
                created_at_ms=created_at_ms,
                deliver_at_ms=deliver_at_ms,
                payload_mbit=float(payload_mbit),
            )
        )

    def submit_peer_task(
        self,
        source_client_id,
        target_client_id,
        task_names,
        data_type,
        frame_id=None,
        created_at_ms=None,
        payload_mbit=0.0,
    ):
        """Submit peer work without routing the result back to the source."""
        return self.submit_task(
            client_id=target_client_id,
            lane="peer",
            task_names=task_names,
            source_id=source_client_id,
            target_id=target_client_id,
            data_type=data_type,
            payload_mbit=payload_mbit,
            frame_id=frame_id,
            created_at_ms=created_at_ms,
        )

    def advance_time(self, interval_ms=None, *, start_work=True, integrate_resources=True):
        """Advance all Edge workers independently and return completed work."""
        elapsed_ms = float(
            self.cfg["simulation"]["timestep_ms"] if interval_ms is None else interval_ms
        )
        if elapsed_ms < 0.0:
            raise ValueError("interval_ms must be non-negative")
        end_time_ms = self.sim_time_ms + elapsed_ms
        # Queued tasks are not running concurrently. Only active work may
        # contribute to contention; Edge can have a different concurrency
        # model from an individual client.
        completed = []
        self._advance_client_edge_uplinks(end_time_ms)
        peer_delivery_events = []
        for worker in self.workers.values():
            cursor_ms = self.sim_time_ms
            while True:
                if worker.current_task is not None:
                    if worker.busy_until_ms > end_time_ms:
                        break
                    task = worker.current_task
                    worker.current_task = None
                    result = {
                        "client_id": task.client_id,
                        "lane": task.lane,
                        "source_id": task.source_id,
                        "target_id": task.target_id,
                        "data_type": task.data_type,
                        "frame_id": task.frame_id,
                        "created_at_ms": task.created_at_ms,
                        "completed_at_ms": worker.busy_until_ms,
                        "started_at_ms": task.started_at_ms,
                        "queue_ms": max(
                            float(task.started_at_ms) - task.arrival_at_ms,
                            0.0,
                        ),
                        "compute_ms": float(task.processing_ms or 0.0),
                        "e2e_latency_ms": (
                            worker.busy_until_ms - task.created_at_ms
                        ),
                        "task_names": task.task_names,
                    }
                    timing = self._timing_window.setdefault(
                        task.lane,
                        self._new_timing_entry(),
                    )
                    timing["completed"] += 1
                    self._workload_window.setdefault(
                        str(task.lane), self._new_workload_entry()
                    )["completed"] += 1
                    timing["by_task"].setdefault(
                        self._task_signature(task), self._new_timing_entry()
                    )["completed"] += 1
                    completed.append(result)
                    if task.target_id is not None:
                        transfer = EdgeTransfer(
                            target_id=int(task.target_id),
                            source_id=task.source_id,
                            data_type=task.data_type,
                            frame_id=task.frame_id,
                            created_at_ms=task.created_at_ms,
                            deliver_at_ms=worker.busy_until_ms,
                            payload_mbit=task.payload_mbit,
                        )
                        if task.lane == "peer" and task.data_type == "render":
                            peer_delivery_events.append((worker.busy_until_ms, transfer))
                        else:
                            transfer.deliver_at_ms = self._reserve_link(
                                "downlink", transfer.target_id, transfer.payload_mbit,
                                worker.busy_until_ms,
                            )
                            self.pending_transfers.append(transfer)
                    cursor_ms = worker.busy_until_ms
                if not start_work or not worker.pending:
                    break
                if worker.pending[0].arrival_at_ms > end_time_ms + 1e-6:
                    break
                task = worker.pending.popleft()
                start_ms = max(cursor_ms, task.arrival_at_ms)
                # Contention was profiled with one process per parallel
                # participant.  Count GPU-active workers, not GPU task names:
                # two clients running motion means N=2, while a single
                # worker's landmark+motion pipeline still means one worker.
                has_gpu_work = any(
                    self._task_uses_gpu(task_name)
                    for task_name in task.task_names
                )
                contention_count = self._gpu_overlap_count(
                    start_ms=start_ms,
                    starting_worker=worker,
                    starting_task=task,
                )
                processing_ms = sum(
                    self._task_latency(task_name, contention_count=contention_count)
                    for task_name in task.task_names
                )
                if has_gpu_work:
                    processing_ms += self.edge_lane_overhead_ms.get(
                        str(task.lane), self.edge_process_overhead_ms
                    )
                task.started_at_ms = start_ms
                task.processing_ms = processing_ms
                timing = self._timing_window.setdefault(
                    task.lane,
                    self._new_timing_entry(),
                )
                timing["started"] += 1
                self._workload_window.setdefault(
                    str(task.lane), self._new_workload_entry()
                )["started"] += 1
                queue_ms = max(start_ms - task.arrival_at_ms, 0.0)
                timing["queue_ms"] += queue_ms
                timing["compute_ms"] += processing_ms
                task_timing = timing["by_task"].setdefault(
                    self._task_signature(task), self._new_timing_entry()
                )
                task_timing["started"] += 1
                task_timing["queue_ms"] += queue_ms
                task_timing["compute_ms"] += processing_ms
                worker.current_task = task
                worker.busy_until_ms = start_ms + processing_ms
                cursor_ms = start_ms
        if integrate_resources:
            self._advance_resources(elapsed_ms)
        self._collect_network_events(end_time_ms)
        # Workers are advanced independently above. Replay their render results
        # chronologically so the transport can drain between completions, even
        # when several completions fall inside the same physical timestep.
        for ready_at_ms, transfer in sorted(peer_delivery_events, key=lambda event: event[0]):
            self._advance_peer_deliveries(ready_at_ms)
            self._queue_peer_delivery(transfer)
        self._advance_peer_deliveries(end_time_ms)
        deliveries = [
            transfer
            for transfer in self.pending_transfers
            if transfer.deliver_at_ms <= end_time_ms + 1e-6
        ]
        self.pending_transfers = [
            transfer
            for transfer in self.pending_transfers
            if transfer.deliver_at_ms > end_time_ms + 1e-6
        ]
        completed_deliveries = []
        for transfer in sorted(deliveries, key=lambda item: item.deliver_at_ms):
            if transfer.data_type.startswith("relay_upload:"):
                transfer.data_type = transfer.data_type.removeprefix("relay_upload:")
                transfer.deliver_at_ms = self._reserve_link(
                    "downlink", transfer.target_id, transfer.payload_mbit, transfer.deliver_at_ms
                )
                self.pending_transfers.append(transfer)
                continue
            completed_deliveries.append(transfer)
            if transfer.data_type in {
                "personalization_state_to_edge",
                "personalization_state_to_client",
            }:
                client = self.clients.get(int(transfer.source_id))
                if client is not None:
                    client.complete_personalization_migration()
                continue
            if transfer.data_type == "avatar_sync_upload":
                source_id = int(transfer.source_id)
                version = int(transfer.frame_id)
                if version <= self.avatar_versions.get(source_id, -1):
                    continue
                self.avatar_versions[source_id] = version
                for target_id, target in self.clients.items():
                    if target_id == source_id:
                        continue
                    if version <= target.received_avatar_versions.get(source_id, -1):
                        continue
                    if source_id in target.placement.peer_loop[1]:
                        # Session forwards directly to the Edge peer worker.
                        target.receive_avatar_sync(source_id, version, transfer.deliver_at_ms)
                        continue
                    self.pending_transfers.append(
                        EdgeTransfer(
                            target_id=int(target_id),
                            source_id=source_id,
                            data_type="avatar_sync_download",
                            frame_id=version,
                            created_at_ms=transfer.created_at_ms,
                            deliver_at_ms=self._reserve_link(
                                "downlink", target_id, transfer.payload_mbit, transfer.deliver_at_ms
                            ),
                            payload_mbit=transfer.payload_mbit,
                        )
                    )
                continue
            target = self.clients.get(transfer.target_id)
            if target is not None:
                downlink = self._network_usage_mbit["downlink"]
                target_id = int(transfer.target_id)
                downlink[target_id] = downlink.get(target_id, 0.0) + float(
                    transfer.payload_mbit
                )
                if transfer.data_type == "avatar_sync_download":
                    target.receive_avatar_sync(
                        source_id=transfer.source_id,
                        version=transfer.frame_id,
                        arrival_at_ms=transfer.deliver_at_ms,
                    )
                elif transfer.data_type == "personalization_motion":
                    target.receive_personalization_input(transfer.deliver_at_ms)
                else:
                    target.receive_peer_data(
                        peer_id=transfer.source_id,
                        data_type=transfer.data_type,
                        frame_count=1,
                        created_at_ms=transfer.created_at_ms,
                        arrival_at_ms=transfer.deliver_at_ms,
                        psnr=(
                            self.clients[transfer.source_id].avatar_psnr()
                            if transfer.source_id in self.clients
                            else None
                        ),
                    )
        self.sim_time_ms = end_time_ms
        self.completed_tasks.extend(completed)
        return {
            "completed_tasks": completed,
            "coalesced_tasks": self.coalesced_tasks,
            "queued_latest": sum(
                len(worker.pending)
                for worker in self.workers.values()
                if worker.pending and self._is_latest_frame_lane(worker.pending[0].lane)
            ),
            "queued_peer_delivery_latest": sum(
                len(pending) for pending in self.pending_peer_deliveries.values()
            ),
            "coalesced_peer_deliveries": self.coalesced_delivery_tasks,
            "coalesced_tasks_by_lane": dict(self.coalesced_tasks_by_lane),
            "coalesced_delivery_by_lane": dict(self.coalesced_delivery_by_lane),
            "deliveries": [
                {
                    "target_id": transfer.target_id,
                    "source_id": transfer.source_id,
                    "data_type": transfer.data_type,
                    "frame_id": transfer.frame_id,
                    "created_at_ms": transfer.created_at_ms,
                    "delivered_at_ms": transfer.deliver_at_ms,
                    "e2e_latency_ms": (
                        transfer.deliver_at_ms - transfer.created_at_ms
                    ),
                        "payload_mbit": transfer.payload_mbit,
                    }
                for transfer in completed_deliveries
            ],
        }

    def next_event_time_ms(self):
        """Earliest worker completion or network event, without advancing it."""
        times = [task.arrival_at_ms for task in self.client_edge_inflight.values()]
        times.extend(transfer.deliver_at_ms for transfer in self.pending_transfers)
        times.extend(
            transfer.stream_release_at_ms if transfer.delivery_recorded else transfer.deliver_at_ms
            for transfer in self.peer_delivery_inflight.values()
        )
        for worker in self.workers.values():
            if worker.current_task is not None:
                times.append(worker.busy_until_ms)
            elif worker.pending:
                times.append(max(self.sim_time_ms, worker.pending[0].arrival_at_ms))
        return min(times, default=float("inf"))

    def get_worker_timing(self, reset=True):
        """Return edge worker queue/compute timing for the current window."""
        by_lane = {}
        total_started = total_completed = 0
        total_queue = total_compute = 0.0
        for lane, raw in self._timing_window.items():
            started = int(raw["started"])
            completed = int(raw["completed"])
            queue_ms = float(raw["queue_ms"])
            compute_ms = float(raw["compute_ms"])
            by_lane[lane] = {
                "started": started,
                "completed": completed,
                "queue_ms_mean": queue_ms / started if started else 0.0,
                "compute_ms_mean": compute_ms / started if started else 0.0,
                "by_task": {
                    task_key: self._timing_summary(task_timing)
                    for task_key, task_timing in raw["by_task"].items()
                },
            }
            total_started += started
            total_completed += completed
            total_queue += queue_ms
            total_compute += compute_ms
        result = {
            "tasks_started": total_started,
            "tasks_completed": total_completed,
            "queue_ms_mean": total_queue / total_started if total_started else 0.0,
            "compute_ms_mean": total_compute / total_started if total_started else 0.0,
            "by_lane": by_lane,
            "active_workers": sum(
                1 for worker in self.workers.values()
                if worker.current_task is not None
            ),
            "pending_latest": sum(
                1 for worker in self.workers.values()
                if worker.pending
                and self._is_latest_frame_lane(worker.pending[0].lane)
            ),
        }
        if reset:
            self._timing_window = {}
        return result

    def get_workload_telemetry(self, reset=True):
        """Return submitted/started/completed work for the current window."""
        by_lane = {
            lane: dict(values)
            for lane, values in self._workload_window.items()
        }
        total = self._new_workload_entry()
        for values in by_lane.values():
            for key in total:
                total[key] += int(values.get(key, 0))
        result = {"total": total, "by_lane": by_lane}
        if reset:
            self._workload_window = {}
        return result

    def _configured_lane_overhead(self, config_name):
        value = getattr(
            getattr(self.cfg, "simulation", None), config_name, None
        )
        if value is None:
            return self.edge_process_overhead_ms
        return max(0.0, float(value))

    @staticmethod
    def _new_timing_entry():
        return {
            "started": 0,
            "completed": 0,
            "queue_ms": 0.0,
            "compute_ms": 0.0,
            "by_task": {},
        }

    @staticmethod
    def _new_workload_entry():
        return {
            "submitted": 0,
            "started": 0,
            "completed": 0,
            "coalesced": 0,
        }

    @staticmethod
    def _task_signature(task):
        return "+".join(str(task_name) for task_name in task.task_names)

    @staticmethod
    def _timing_summary(raw):
        started = int(raw["started"])
        return {
            "started": started,
            "completed": int(raw["completed"]),
            "queue_ms_mean": float(raw["queue_ms"]) / started if started else 0.0,
            "compute_ms_mean": float(raw["compute_ms"]) / started if started else 0.0,
        }

    @staticmethod
    def _peer_delivery_key(transfer):
        return int(transfer.target_id)

    def _queue_peer_delivery(self, transfer):
        """Queue Edge render results in one bounded outbox per target client."""
        key = self._peer_delivery_key(transfer)
        if key not in self.peer_delivery_inflight:
            self._start_peer_delivery(transfer, transfer.deliver_at_ms)
            return
        pending = self.pending_peer_deliveries.setdefault(key, deque())
        if len(pending) >= self.queue_maxsize:
            pending.popleft()
            self.coalesced_delivery_tasks += 1
            self.coalesced_delivery_by_lane["peer"] = (
                self.coalesced_delivery_by_lane.get("peer", 0) + 1
            )
        pending.append(transfer)

    @staticmethod
    def _render_result_extra_wait_ms(payload_mbit, bandwidth_mbps, k=2.0):
        """Hold the result stream for (k-1) serialization times after arrival."""
        if not math.isfinite(k) or k < 1.0:
            raise ValueError("edge result time multiplier k must be finite and at least 1")
        return (k - 1.0) * EdgeServer._transfer_ms(payload_mbit, bandwidth_mbps)

    def _start_peer_delivery(self, transfer, ready_at_ms):
        client = self.clients[int(transfer.target_id)]
        extra_wait_ms = self._render_result_extra_wait_ms(
            transfer.payload_mbit, client.bandwidth, k=self.edge_result_time_multiplier
        )
        transfer.deliver_at_ms = self._reserve_link(
            "downlink", transfer.target_id, transfer.payload_mbit, ready_at_ms
        )
        transfer.stream_release_at_ms = transfer.deliver_at_ms + extra_wait_ms
        transfer.delivery_recorded = False
        self.peer_delivery_inflight[self._peer_delivery_key(transfer)] = transfer

    def _advance_peer_deliveries(self, until_ms):
        """Deliver data on arrival, then release the result stream after its hold."""
        for key in list(self.peer_delivery_inflight):
            transfer = self.peer_delivery_inflight[key]
            while transfer.deliver_at_ms <= until_ms + 1e-6:
                if not transfer.delivery_recorded:
                    self.pending_transfers.append(transfer)
                    transfer.delivery_recorded = True
                if transfer.stream_release_at_ms > until_ms + 1e-6:
                    break
                pending = self.pending_peer_deliveries.get(key)
                if not pending:
                    del self.peer_delivery_inflight[key]
                    break
                next_transfer = pending.popleft()
                if not pending:
                    del self.pending_peer_deliveries[key]
                self._start_peer_delivery(
                    next_transfer, max(transfer.stream_release_at_ms, next_transfer.deliver_at_ms)
                )
                transfer = next_transfer

    def _worker_key(self, client_id, lane, source_id=None):
        if lane == "peer":
            # One Edge peer worker serializes rendering for every source peer
            # visible to the target client.
            return f"peer:{int(client_id)}"
        return f"{lane}:{int(client_id)}"

    @staticmethod
    def _is_latest_frame_lane(lane):
        """Return whether a lane applies latest-only frame queueing."""
        return str(lane) in {"peer", "self"}

    def _reserve_link(self, direction, client_id, payload_mbit, ready_at_ms):
        """Reserve a whole message on one client/direction's shared FIFO link.

        Keep the rate sampled at reservation time; propagation does not occupy
        the link. Latest-only pending frames call this only when selected.
        """
        free_at = self.uplink_free_at_ms if direction == "uplink" else self.downlink_free_at_ms
        latency = self._client_to_edge_latency if direction == "uplink" else self._edge_to_client_latency
        start_at_ms = max(float(ready_at_ms), free_at.get(int(client_id), 0.0))
        delay_ms = latency(client_id, payload_mbit)
        free_at[int(client_id)] = start_at_ms + max(0.0, delay_ms - self.edge_one_way_delay_ms)
        return start_at_ms + delay_ms

    def _client_to_edge_latency(self, client_id, payload_mbit):
        client = self.clients.get(int(client_id))
        if client is None:
            return self.edge_one_way_delay_ms
        return self.edge_one_way_delay_ms + self._transfer_ms(
            payload_mbit,
            client.bandwidth,
        )

    def _edge_to_client_latency(self, client_id, payload_mbit):
        client = self.clients.get(int(client_id))
        if client is None:
            return self.edge_one_way_delay_ms
        return self.edge_one_way_delay_ms + self._transfer_ms(
            payload_mbit,
            client.bandwidth,
        )

    @staticmethod
    def _transfer_ms(payload_mbit, bandwidth_mbps):
        if payload_mbit <= 0.0 or bandwidth_mbps <= 0.0:
            return 0.0
        return float(payload_mbit / bandwidth_mbps * 1000.0)

    def _task_uses_gpu(self, task_name):
        profile = self.get_task_profile(task_name)
        runtime = profile.get("runtime_performance", {})
        return float(runtime.get("avg_gpu_percent", runtime.get("avg_gpu_util", 0.0))) > 0.0

    def _task_latency(self, task_name, contention_count=None):
        profile = self.get_task_profile(task_name)
        runtime = profile.get("runtime_performance", {})
        if task_name == "personalization":
            task_config = profile.get("metadata", {}).get("task_config", {})
            profile_iter = max(int(task_config.get("profile_iter", 1)), 1)
            latency_ms = float(
                runtime.get(
                    "latency_per_iteration_mean_ms",
                    float(runtime.get("latency_mean_ms", 0.0)) / profile_iter,
                )
            )
        else:
            latency_ms = float(runtime.get("latency_mean_ms", 0.0))
        latency_std_ms = float(runtime.get("latency_std_ms", 0.0))
        if (
            latency_std_ms > 0.0
            and getattr(self, "rng", None) is not None
        ):
            latency_ms = float(self.rng.normal(latency_ms, latency_std_ms))
        latency_ms = max(0.0, latency_ms)
        is_gpu_task = self._task_uses_gpu(task_name)
        if contention_count is None:
            contention_count = self.resources.active_gpu_task_count + (
                1 if is_gpu_task else 0
            )
        fitted_latency_ms = None
        if (
            is_gpu_task
            and self.profile_manager is not None
            and self.cfg["simulation"]["profile"]["contention"]["enabled"]
        ):
            fitted_latency_ms = self.profile_manager.get_contention_latency_ms(
                0,
                task_name,
                contention_count,
            )
        if fitted_latency_ms is not None:
            latency_ms = fitted_latency_ms
            fitted_std_ms = self.profile_manager.get_contention_latency_std_ms(
                0,
                task_name,
                contention_count,
            )
            if (
                (fitted_std_ms or 0.0) > 0.0
                and getattr(self, "rng", None) is not None
            ):
                latency_ms = float(self.rng.normal(latency_ms, fitted_std_ms))
        multiplier = (
            1.0
            if fitted_latency_ms is not None
            else contention_multiplier(
                self.cfg,
                contention_count,
                task_count_coeff=self.contention_task_count_coeff,
            )
            if is_gpu_task
            else 1.0
        )
        latency_ms = max(0.0, latency_ms) * multiplier
        self.resources.cpu_demand_percent_ms += latency_ms * float(
            runtime.get("avg_cpu_percent", 0.0)
        )
        self.resources.gpu_demand_percent_ms += latency_ms * float(
            runtime.get("avg_gpu_percent", runtime.get("avg_gpu_util", 0.0))
        )
        self.resources.ram_demand_mb_ms += latency_ms * float(
            runtime.get("avg_ram_mb", 0.0)
        )
        self.resources.vram_demand_mb_ms += latency_ms * float(
            runtime.get("avg_vram_mb", 0.0)
        )
        self.resources.active_tasks.add(task_name)
        return latency_ms

    def _active_gpu_worker_count(self):
        """Count workers currently executing GPU work on the Edge.

        A worker may contain a multi-stage pipeline, but its stages execute
        serially in that worker.  Contention therefore follows the number of
        parallel GPU-active workers, matching the process-level contention
        measurements, rather than counting task names in each pipeline.
        Pending tasks are excluded until they become current work.
        """
        return sum(
            1
            for worker in self.workers.values()
            if worker.current_task is not None
            and any(
                self._task_uses_gpu(task_name)
                for task_name in worker.current_task.task_names
            )
        )

    def _gpu_overlap_count(self, start_ms, starting_worker, starting_task):
        """Estimate GPU workers overlapping the worker being started.

        After the environment processes completions and arrivals, other idle
        workers can be ready at this same timestamp. Count running GPU workers
        and those ready candidates, including the starting worker exactly once.
        """
        if not self._task_uses_gpu_for_task(starting_task):
            return 0

        count = 1
        for other in self.workers.values():
            if other is starting_worker:
                continue
            current = other.current_task
            if current is not None:
                if other.busy_until_ms > float(start_ms) + 1e-6:
                    if self._task_uses_gpu_for_task(current):
                        count += 1
                    # A CPU-active worker cannot start its queued GPU task.
                    continue

            if not other.pending:
                continue
            candidate = other.pending[0]
            if candidate.arrival_at_ms <= float(start_ms) + 1e-6:
                if self._task_uses_gpu_for_task(candidate):
                    count += 1
        return count

    def _task_uses_gpu_for_task(self, task):
        return any(
            self._task_uses_gpu(task_name)
            for task_name in task.task_names
        )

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
        resources.ram_ratio = self._ratio(resources.current_ram_mb, self.capacity.ram_mb)
        resources.vram_ratio = self._ratio(resources.current_vram_mb, self.capacity.vram_mb)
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
        if all(
            value == 0.0
            for value in (
                resources.cpu_demand_percent_ms,
                resources.gpu_demand_percent_ms,
                resources.ram_demand_mb_ms,
                resources.vram_demand_mb_ms,
            )
        ):
            resources.active_tasks.clear()
            resources.active_gpu_tasks.clear()
            resources.active_gpu_task_count = 0

    @staticmethod
    def _ratio(value, capacity):
        if capacity <= 0.0:
            return 0.0
        return float(value / capacity)


class ClientNode:
    """Client node with identity, bandwidth, capacity, and resources."""

    def __init__(
        self,
        client_id,
        node_id=None,
        profile_manager=None,
        bandwidth=0.0,
        cfg=None,
        rng=None,
    ):
        if cfg is None:
            raise ValueError("ClientNode requires a config")
        self.cfg = cfg
        self.client_id = int(client_id)
