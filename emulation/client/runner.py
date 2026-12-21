"""Command-line entry point for the emulation client."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.config import DEFAULT_RUNTIME_CONFIG_PATH, PROJECT_ROOT, load_client_runtime_config
from emulation.client.server import build_server
from emulation.common.terminal import TerminalColor
from emulation.network.bandwidth import BandwidthEmulator, resolve_emulation_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load an emulation client configuration.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a server configuration under config/servers.",
    )
    parser.add_argument(
        "--client-id",
        required=True,
        help="Client ID defined in the selected server configuration.",
    )
    parser.add_argument(
        "--default-config",
        default=str(DEFAULT_RUNTIME_CONFIG_PATH),
        help="Path to the emulation default YAML configuration.",
    )
    debug_group = parser.add_mutually_exclusive_group()
    debug_group.add_argument("--debug", action="store_true", dest="debug", help="Save peer render JPEGs.")
    debug_group.add_argument("--no-debug", action="store_false", dest="debug", help="Disable peer render JPEG saving.")
    parser.set_defaults(debug=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_client_runtime_config(
        server_config_path=args.config,
        client_id=args.client_id,
        default_config_path=args.default_config,
    )
    if args.debug is not None:
        config.defaults["runtime"]["debug"] = args.debug
    runtime = build_server(config)
    bandwidth = None

    print(f"Loaded client configuration for {config.client.client_id}")
    print(f"Experiment: {config.server.experiment_id}")
    print(f"Client host: {config.client.host}")
    print(f"Default config: {Path(args.default_config)}")
    print(f"Server config: {Path(args.config)}")

    try:
        runtime.start()
        print(
            f"{TerminalColor.YELLOW}"
            f"[Client] Connected endpoints: {runtime.edge_connections.targets}"
            f"{TerminalColor.RESET}",
            flush=True,
        )
        runtime.preload_pipelines()
        print(f"{TerminalColor.YELLOW}[Client] Pipelines preloaded{TerminalColor.RESET}", flush=True)
        avatar_version = runtime.export_avatar_to_session(force=True)
        print(
            f"{TerminalColor.YELLOW}[Client] Initial avatar uploaded: "
            f"version={avatar_version}{TerminalColor.RESET}",
            flush=True,
        )
        runtime.wait_for_initial_peer_avatars()
        print(f"{TerminalColor.YELLOW}[Client] Peer avatars loaded{TerminalColor.RESET}", flush=True)
        assignment, trace_scale_factor = runtime.get_network_assignment()
        print(
            f"[Client] Network settings received from Edge via Session: "
            f"client_id={config.client.client_id}, "
            f"bandwidth_emulation_enabled={str(assignment is not None).lower()}, "
            f"trace={assignment.get('name') if assignment is not None else None}, "
            f"trace_scale_factor={trace_scale_factor:g}",
            flush=True,
        )
        if assignment is not None:
            defaults = {
                **config.defaults,
                "network": {
                    **config.defaults.get("network", {}),
                    "bandwidth_emulation_enabled": True,
                    "trace_scale_factor": trace_scale_factor,
                },
            }
            network_config = resolve_emulation_config(
                defaults, config.client.network_interface, PROJECT_ROOT
            )
            bandwidth = BandwidthEmulator(
                {config.client.client_id: config.server.edge["host"]},
                {config.client.client_id: assignment},
                network_config,
            )
        runtime.register_ready()
        print(f"{TerminalColor.YELLOW}[Client] Ready signal sent to Session{TerminalColor.RESET}", flush=True)
        runtime.wait_for_experiment_start()
        if bandwidth is not None:
            bandwidth.start()
        print(f"{TerminalColor.BRIGHT_GREEN}[Client] Experiment started{TerminalColor.RESET}", flush=True)
        frame_count = runtime.run_self_pipeline()
        print(f"Self frames read: {frame_count}")
    finally:
        if bandwidth is not None:
            bandwidth.stop()
        runtime.stop()


if __name__ == "__main__":
    main()
