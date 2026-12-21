"""Command-line entrypoint for the minimal edge runtime."""

from __future__ import annotations

import argparse
import threading

from common.config import (
    DEFAULT_RUNTIME_CONFIG_PATH,
    PROJECT_ROOT,
    load_edge_runtime_config,
    load_session_runtime_config,
)
from emulation.edge.server import build_server
from emulation.edge.session import build_session
from emulation.dashboard import DashboardServer
from emulation.common.terminal import TerminalColor
from emulation.network.bandwidth import (
    BandwidthEmulator,
    choose_network_trace_assignments,
    resolve_emulation_config,
)


def _run_experiment_duration(
    session_runtime,
    edge_runtime,
    bandwidth: BandwidthEmulator | None,
    bandwidth_lock: threading.Lock,
    session_duration_sec: float,
    finished: threading.Event,
) -> None:
    """Start timing at the readiness barrier and end the Edge experiment."""
    while edge_runtime.is_running:
        if session_runtime.start_barrier.wait_for_start(timeout=0.5):
            with bandwidth_lock:
                if finished.is_set():
                    return
                if bandwidth is not None:
                    bandwidth.start()
            edge_runtime.start_resource_monitor()
            if not finished.wait(session_duration_sec):
                print(
                    f"{TerminalColor.CYAN}{edge_runtime.session_quality_summary()}"
                    f"{TerminalColor.RESET}",
                    flush=True,
                )
                print(
                    f"{TerminalColor.YELLOW}[Edge] Session duration elapsed; shutting down"
                    f"{TerminalColor.RESET}",
                    flush=True,
                )
            finished.set()
            return


def _print_started_endpoints(edge_runtime, session_runtime, experiment_id: str) -> None:
    """Report reachable endpoints before potentially slow worker preload."""
    print(
        f"{TerminalColor.YELLOW}[Edge] Data runtime started for {experiment_id}{TerminalColor.RESET}",
        flush=True,
    )
    print(
        f"{TerminalColor.YELLOW}[Edge] data endpoint: {edge_runtime.endpoints['data']}"
        f"{TerminalColor.RESET}",
        flush=True,
    )
    print(f"{TerminalColor.YELLOW}[Session] endpoints: {session_runtime.endpoints}{TerminalColor.RESET}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the emulation edge runtime.")
    parser.add_argument("--config", required=True, help="Path to a config/servers JSON file.")
    parser.add_argument(
        "--default-config",
        default=str(DEFAULT_RUNTIME_CONFIG_PATH),
        help="Path to the emulation default YAML configuration.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    edge_config = load_edge_runtime_config(args.config, args.default_config)
    session_config = load_session_runtime_config(args.config, args.default_config)
    network_config = resolve_emulation_config(
        edge_config.defaults,
        str(edge_config.server.edge.get("network_interface", "")),
        PROJECT_ROOT,
    )
    network_assignments = choose_network_trace_assignments(
        [client.client_id for client in edge_config.server.clients],
        edge_config.defaults,
        network_config,
    )
    if network_assignments:
        assigned_traces = ", ".join(
            f"{client_id}={assignment['name']}"
            for client_id, assignment in network_assignments.items()
        )
        print(f"[Edge] Network traces: {assigned_traces}", flush=True)
    session_duration_sec = float(
        edge_config.defaults.get("runtime", {}).get("session_duration_sec", 0.0)
    )
    use_dashboard = bool(edge_config.defaults.get("runtime", {}).get("use_dashboard", True))
    if session_duration_sec <= 0:
        raise ValueError("runtime.session_duration_sec must be greater than zero")
    edge_runtime = build_server(edge_config)
    session_runtime = build_session(session_config)
    bandwidth = (
        BandwidthEmulator(
            {client.client_id: client.host for client in edge_config.server.clients},
            network_assignments,
            network_config,
        )
        if network_config is not None
        else None
    )
    session_runtime.set_avatar_sync_sink(edge_runtime.record_avatar_sync)
    session_runtime.set_network_assignments(
        network_assignments,
        float(network_config.get("trace_scale_factor", 1.0)) if network_config is not None else 1.0,
        bandwidth_emulation_enabled=network_config is not None,
    )
    edge_runtime.set_session_placement_updater(session_runtime.update_placement)
    dashboard = None
    if use_dashboard:
        dashboard = DashboardServer(
            f"{session_config.host}:{session_config.dashboard_port}",
            edge_runtime,
            edge_config.server.experiment_id,
            [client.client_id for client in edge_config.server.clients],
        )
    dashboard_started = False

    finished = threading.Event()
    bandwidth_lock = threading.Lock()
    try:
        if dashboard is not None:
            dashboard.start()
            dashboard_started = True
            print(
                f"[Edge] Dashboard listening on http://{session_config.host}:{session_config.dashboard_port}",
                flush=True,
            )
        session_runtime.start()
        edge_runtime.start(
            on_communication_ready=lambda: _print_started_endpoints(
                edge_runtime,
                session_runtime,
                edge_config.server.experiment_id,
            )
        )
        threading.Thread(
            target=_run_experiment_duration,
            args=(session_runtime, edge_runtime, bandwidth, bandwidth_lock, session_duration_sec, finished),
            name="edge-experiment-duration",
            daemon=True,
        ).start()
        while not finished.wait(timeout=0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        finished.set()
        with bandwidth_lock:
            if bandwidth is not None:
                bandwidth.stop()
        if dashboard_started and dashboard is not None:
            dashboard.close()
        edge_runtime.stop()
        session_runtime.stop()


if __name__ == "__main__":
    main()
