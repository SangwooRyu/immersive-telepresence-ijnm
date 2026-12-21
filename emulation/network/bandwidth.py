"""Destination-IP based bandwidth emulation for real experiments.

The emulator uses an HTB egress qdisc.  Only traffic whose destination is a
configured peer IP is put in a limited class; the default class is unlimited.
This is deliberately egress-only: client egress limits client -> edge and
edge egress limits edge -> client.
"""

from __future__ import annotations

import random
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Mapping


def _resolve_ipv4(host: str) -> str:
    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
        return host
    addresses = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    if not addresses:
        raise RuntimeError(f"could not resolve IPv4 address for {host!r}")
    return addresses[0][4][0]


def _route_interface(target_ip: str) -> str:
    result = subprocess.run(
        ["ip", "route", "get", target_ip],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"\bdev\s+(\S+)", result.stdout)
    if not match:
        raise RuntimeError(f"could not determine route interface for {target_ip}: {result.stdout}")
    return match.group(1)


def _trace_files(trace_dir: str) -> list[Path]:
    root = Path(trace_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"bandwidth trace directory does not exist: {root}")
    return sorted(path for path in root.rglob("*") if path.is_file())


def _load_trace(path: Path, scale: float = 1.0) -> list[tuple[float, float]]:
    rows: list[tuple[float, float]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = re.split(r"[\s,]+", line)
        if len(fields) < 2:
            raise ValueError(f"invalid bandwidth trace row {path}:{line_number}")
        rows.append((float(fields[0]), float(fields[1]) * scale))
    if not rows:
        raise ValueError(f"bandwidth trace is empty: {path}")
    return sorted(rows)


def choose_trace_assignments(
    client_ids: list[str], trace_dir: str, seed: int, scale: float = 1.0
) -> dict[str, dict[str, Any]]:
    """Select one trace per client, centrally and reproducibly for a session."""
    paths = _trace_files(trace_dir)
    rng = random.Random(seed)
    return {
        client_id: {"name": str(path.relative_to(Path(trace_dir)))}
        for client_id, path in ((client_id, rng.choice(paths)) for client_id in client_ids)
    }


def resolve_emulation_config(
    defaults: Mapping[str, Any], network_interface: str, project_root: Path
) -> dict[str, Any] | None:
    """Resolve one host's bandwidth-emulation configuration."""
    network_config = dict(defaults.get("network", {}))
    if not network_config.get("bandwidth_emulation_enabled", False):
        return None

    trace_dir = Path(str(network_config["trace_dir"]))
    if not trace_dir.is_absolute():
        trace_dir = project_root / trace_dir
    policy_mode = str(defaults["runtime"]["edge_policy"].get("mode", ""))
    trace_set = "train" if policy_mode == "dqn-train" else "test"
    if trace_dir.name not in {"train", "test"}:
        trace_dir /= trace_set
    network_config["trace_dir"] = str(trace_dir)
    network_config["interface"] = network_interface
    return network_config


def choose_network_trace_assignments(
    client_ids: list[str], defaults: Mapping[str, Any], network_config: Mapping[str, Any] | None
) -> dict[str, dict[str, Any]]:
    """Choose stable per-client traces once for one experiment."""
    if network_config is None:
        return {}
    return choose_trace_assignments(
        client_ids,
        str(network_config["trace_dir"]),
        int(defaults["seed"]),
        float(network_config.get("trace_scale_factor", 1.0)),
    )


class BandwidthEmulator:
    def __init__(self, targets: dict[str, str], assignments: dict[str, dict[str, Any]], config: dict[str, Any]):
        self.targets = {key: _resolve_ipv4(value) for key, value in targets.items()}
        self.assignments = assignments
        self.config = config
        self.interface = str(config.get("interface", ""))
        # Root/capable deployments call tc directly. For normal users, use
        # non-interactive sudo; sudoers must grant tc with NOPASSWD.
        self.command_prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
        self.max_mbps = float(config.get("max_bandwidth_mbps", 1000.0))
        trace_dir = Path(str(config["trace_dir"]))
        scale = float(config.get("trace_scale_factor", 1.0))
        self.assignments = {
            client_id: {**assignment, "rows": _load_trace(trace_dir / assignment["name"], scale)}
            for client_id, assignment in assignments.items()
        }
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.installed = False
        self._lifecycle_lock = threading.RLock()

    def _run(self, *args: str) -> None:
        subprocess.run(self.command_prefix + list(args), check=True)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self.installed or not self.targets:
                return
            if not self.interface:
                self.interface = _route_interface(next(iter(self.targets.values())))
            try:
                self._run("tc", "qdisc", "replace", "dev", self.interface, "root", "handle", "1:", "htb", "default", "1")
                self.installed = True
                self._run("tc", "class", "replace", "dev", self.interface, "parent", "1:", "classid", "1:1", "htb", "rate", f"{self.max_mbps:g}mbit")
                for index, (client_id, target_ip) in enumerate(self.targets.items(), 10):
                    class_id = f"1:{index}"
                    initial_rate = max(float(self.assignments[client_id]["rows"][0][1]), 0.01)
                    self._run("tc", "class", "replace", "dev", self.interface, "parent", "1:1", "classid", class_id, "htb", "rate", f"{initial_rate:g}mbit", "ceil", f"{initial_rate:g}mbit")
                    self._run("tc", "filter", "replace", "dev", self.interface, "parent", "1:", "protocol", "ip", "pref", str(20000 + index), "u32", "match", "ip", "dst", f"{target_ip}/32", "flowid", class_id)
                self.stop_event.clear()
                self.thread = threading.Thread(target=self._replay, name="bandwidth-emulator", daemon=True)
                self.thread.start()
            except Exception:
                self._remove_qdisc()
                self.installed = False
                self.thread = None
                raise

    def _replay(self) -> None:
        started = time.monotonic()
        while not self.stop_event.is_set():
            elapsed = time.monotonic() - started
            next_deadline = None
            for index, client_id in enumerate(self.targets, 10):
                rows = self.assignments[client_id]["rows"]
                duration = max(rows[-1][0], 0.001)
                sample_time = elapsed % duration
                rate = rows[0][1]
                for timestamp, candidate in rows:
                    if timestamp <= sample_time:
                        rate = candidate
                    else:
                        next_deadline = timestamp if next_deadline is None else min(next_deadline, timestamp)
                        break
                try:
                    effective_rate = max(rate, 0.01)
                    self._run("tc", "class", "change", "dev", self.interface, "parent", "1:1", "classid", f"1:{index}", "htb", "rate", f"{effective_rate:g}mbit", "ceil", f"{effective_rate:g}mbit")
                except (subprocess.CalledProcessError, OSError):
                    if not self.stop_event.is_set():
                        raise
            wait = 0.1 if next_deadline is None else max(0.01, next_deadline - (time.monotonic() - started) % max(rows[-1][0], 0.001))
            self.stop_event.wait(min(wait, 0.5))

    def stop(self) -> None:
        with self._lifecycle_lock:
            self.stop_event.set()
            if self.thread is not None:
                self.thread.join(timeout=2)
                self.thread = None
            if self.installed:
                self._remove_qdisc()
                self.installed = False

    def _remove_qdisc(self) -> None:
        if not self.interface:
            return
        try:
            self._run("tc", "qdisc", "del", "dev", self.interface, "root")
        except (subprocess.CalledProcessError, OSError):
            pass
