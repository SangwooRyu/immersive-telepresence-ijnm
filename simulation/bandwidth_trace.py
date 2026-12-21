import os

import numpy as np

try:
    from common.config import PROJECT_ROOT
except ImportError:
    PROJECT_ROOT = None


def configure_stable_bandwidth(cfg):
    """Disable traces and noise before constructing the simulation environment."""
    cfg["network"].update(trace_dir="", trace_scale_factor=1.0, noise_std=0.0)


class BandwidthTraceManager:
    """
    Replays bandwidth traces at simulation timestep granularity.

    Trace files contain whitespace-separated ``time_seconds bandwidth_mbps``
    columns. One trace is selected per active client.
    """
    def __init__(self, cfg, test_mode=False):
        self.max_num_clients = int(cfg["simulation"]["max_num_clients"])
        self.active_num_clients = self.max_num_clients
        self.timestep_s = cfg["simulation"]["timestep_ms"] / 1000.0
        self.min_bw = 0.0
        self.default_bw = 1000.0 # cfg["network"]["default_bandwidth_mbps"]
        self.noise_std = cfg["network"]["noise_std"]
        self.scale_factor = float(cfg["network"]["trace_scale_factor"])
        trace_dir = self._resolve_path(cfg["network"]["trace_dir"])
        if trace_dir and os.path.basename(os.path.normpath(trace_dir)) not in {"train", "test", "validation"}:
            trace_dir = os.path.join(trace_dir, "test" if test_mode else "train")
        self.trace_pool = self._load_trace_pool(trace_dir)
        self.selected_traces = None
        self.selected_trace_names = []

    @staticmethod
    def _resolve_path(path):
        if not path or os.path.isabs(path) or PROJECT_ROOT is None:
            return path
        return os.path.join(str(PROJECT_ROOT), path)

    def reset(self, rng=None, num_clients=None, trace_names=None):
        self.active_num_clients = (
            self.max_num_clients if num_clients is None else int(num_clients)
        )
        if trace_names is not None:
            if len(trace_names) != self.active_num_clients:
                raise ValueError("trace_names must contain exactly one trace per active client")
            selected = []
            for name in trace_names:
                matches = [trace for trace in self.trace_pool if trace["name"] == name]
                if len(matches) != 1:
                    raise ValueError(f"Trace name must identify exactly one loaded trace: {name}")
                selected.append(matches[0])
            self.selected_traces = selected
            self.selected_trace_names = [trace["name"] for trace in selected]
            return
        if not self.trace_pool:
            self.selected_traces = None
            self.selected_trace_names = []
            return

        num_traces = len(self.trace_pool)
        if rng is None:
            selected_indices = np.random.randint(0, num_traces, size=self.active_num_clients)
        else:
            selected_indices = rng.integers(0, num_traces, size=self.active_num_clients)
        self.selected_traces = [self.trace_pool[idx] for idx in selected_indices]
        self.selected_trace_names = [trace["name"] for trace in self.selected_traces]

    def get_bandwidths(self, step_idx, rng=None):
        sim_time_s = step_idx * self.timestep_s
        if self.selected_traces is not None:
            bws = np.array(
                [self._sample_per_client_trace(trace, sim_time_s) for trace in self.selected_traces],
                dtype=np.float32,
            )
        else:
            bws = np.full(self.active_num_clients, self.default_bw, dtype=np.float32)

        if self.noise_std > 0.0 and rng is not None:
            bws += rng.normal(0.0, self.noise_std, self.active_num_clients)

        if self.selected_traces is not None:
            bws = bws * self.scale_factor
        return np.maximum(bws, self.min_bw).astype(np.float32)

    def _load_trace_pool(self, trace_dir):
        if not trace_dir or not os.path.isdir(trace_dir):
            return []

        traces = []
        # Trace datasets are commonly split into subdirectories such as
        # ``train`` and ``test``. Load numeric trace files recursively from
        # the configured project-root directory.
        for root, directories, names in os.walk(trace_dir):
            directories.sort()
            for name in sorted(names):
                path = os.path.join(root, name)
                if os.path.isfile(path):
                    traces.append(self._load_per_client_trace(path))
        return traces

    def _load_per_client_trace(self, trace_path):
        data = np.loadtxt(trace_path, dtype=np.float32)
        data = np.atleast_2d(data)
        if data.shape[1] < 2:
            raise ValueError(f"Bandwidth trace must have at least two columns: {trace_path}")

        times = data[:, 0]
        bandwidths = np.maximum(data[:, 1], self.min_bw)
        order = np.argsort(times)
        times = times[order]
        bandwidths = bandwidths[order]
        return {
            "name": os.path.basename(trace_path),
            "times": times,
            "bandwidths": bandwidths,
        }

    def _sample_per_client_trace(self, trace, sim_time_s):
        times = trace["times"]
        bandwidths = trace["bandwidths"]
        if len(times) == 1:
            return bandwidths[0]

        trace_duration_s = times[-1] - times[0]
        if trace_duration_s <= 0.0:
            return bandwidths[-1]

        # Loop traces when an episode runs longer than the measured trace.
        wrapped_time_s = ((sim_time_s - times[0]) % trace_duration_s) + times[0]
        # Emulation changes the measured bandwidth at discrete control
        # samples. Keep the most recent sample until the next trace time
        # instead of interpolating between measurements.
        sample_idx = int(np.searchsorted(times, wrapped_time_s, side="right") - 1)
        sample_idx = max(0, min(sample_idx, len(bandwidths) - 1))
        return bandwidths[sample_idx]
