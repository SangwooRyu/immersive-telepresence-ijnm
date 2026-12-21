import json
import os

import numpy as np
from scipy.optimize import curve_fit


def fractional_power_curve(x, psnr_max, a, beta, alpha):
    return psnr_max - a / ((1.0 + beta * x) ** alpha)

def exp_curve(x, a, b, c):
    return a - b * np.exp(-c * x)

def hill_curve(x, a, b, k, n):
    return a + b * (x**n) / (k**n + x**n)

def rolling_median(values, window_size):
    """Return a centered rolling median with edge-value padding."""
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("QoE smoothing window must be a positive odd integer")
    if window_size == 1:
        return values.copy()
    padding = window_size // 2
    padded = np.pad(values, (padding, padding), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_size)
    return np.median(windows, axis=-1).astype(np.float32)


class FittedQoECurve:
    def __init__(self, seq_name, iters, values, fit_type, smoothing_window=1, enabled=True):
        self.seq_name = seq_name
        self.iters = iters.astype(np.float32)
        self.raw_values = values.astype(np.float32)
        self.fit_type = fit_type
        self.enabled = enabled
        self.smoothing_window = int(smoothing_window)
        self.smoothed_values = rolling_median(self.raw_values, self.smoothing_window)
        self.mono_values = np.maximum.accumulate(self.smoothed_values)
        self.params = None
        self.fit_failed = False
        self.min_value = float(self.mono_values[0])
        self.max_value = float(self.mono_values[-1])
        self._fit()
        self.score_min = float(self.evaluate(self.iters[0]))
        self.score_max = float(self.evaluate(self.iters[-1]))

    def evaluate(self, iteration):
        x = np.asarray(iteration, dtype=np.float32)
        if not self.enabled:
            x = np.zeros_like(x)
        if self.params is None:
            value = np.interp(x, self.iters, self.mono_values)
        else:
            value = self._curve(x, *self.params)
        return np.clip(value, self.min_value, self.max_value)

    def normalized_score(self, iteration):
        denom = max(self.score_max - self.score_min, 1e-6)
        score = (self.evaluate(iteration) - self.score_min) / denom
        return float(np.clip(score, 0.0, 1.0))

    def improvement(self, prev_iteration, curr_iteration):
        return float(self.evaluate(curr_iteration) - self.evaluate(prev_iteration))

    def _fit(self):
        try:
            if self.fit_type == "frac":
                p0 = [self.max_value + 1.0, self.max_value - self.min_value, 0.001, 0.5]
                bounds = ([self.max_value, 0.0, 1e-8, 1e-3], [100.0, 100.0, 1.0, 2.0])
                self.params, _ = curve_fit(
                    fractional_power_curve,
                    self.iters,
                    self.mono_values,
                    p0=p0,
                    bounds=bounds,
                    maxfev=100000,
                )
            elif self.fit_type == "exp":
                p0 = [self.max_value, self.max_value - self.min_value, 0.005]
                self.params, _ = curve_fit(
                    exp_curve,
                    self.iters,
                    self.mono_values,
                    p0=p0,
                    maxfev=100000,
                )
            elif self.fit_type == "hill":
                p0 = [self.min_value, self.max_value - self.min_value, 500.0, 2.0]
                bounds = ([0.0, 0.0, 1.0, 0.5], [100.0, 100.0, 1e5, 10.0])
                self.params, _ = curve_fit(
                    hill_curve,
                    self.iters,
                    self.mono_values,
                    p0=p0,
                    bounds=bounds,
                    maxfev=100000,
                )
            else:
                raise ValueError(f"Unsupported QoE fit type: {self.fit_type}")
        except (RuntimeError, ValueError, FloatingPointError):
            self.params = None
            self.fit_failed = True

    def _curve(self, x, *params):
        if self.fit_type == "frac":
            return fractional_power_curve(x, *params)
        if self.fit_type == "exp":
            return exp_curve(x, *params)
        if self.fit_type == "hill":
            return hill_curve(x, *params)
        raise ValueError(f"Unsupported QoE fit type: {self.fit_type}")


class QoEModelManager:
    def __init__(self, cfg):
        self.model_root = cfg["simulation"]["qoe"]["model_root"]
        self.fit_type = cfg["simulation"]["qoe"]["fit_type"]
        self.metric = cfg["simulation"]["qoe"]["metric"]
        self.client_mapping = cfg["simulation"]["qoe"]["client_mapping"]
        self.smoothing_window = cfg["simulation"]["qoe"].get("smoothing_window", 1)
        self.enabled = cfg["simulation"]["qoe"].get("enabled", True)
        self.curves = self._load_curves()

    def assign_client_curves(self, num_clients, rng=None):
        if not self.curves:
            return [None for _ in range(num_clients)]

        if self.client_mapping == "ordered":
            return [self.curves[idx % len(self.curves)] for idx in range(num_clients)]
        if self.client_mapping != "random":
            raise ValueError(f"Unsupported QoE client mapping: {self.client_mapping}")

        num_curves = len(self.curves)
        if rng is None:
            indices = np.random.randint(0, num_curves, size=num_clients)
        else:
            indices = rng.integers(0, num_curves, size=num_clients)
        return [self.curves[idx] for idx in indices]

    def _load_curves(self):
        if not os.path.isdir(self.model_root):
            return []

        curves = []
        for filename in sorted(os.listdir(self.model_root)):
            if not (filename.startswith("qoe_") and filename.endswith(".json")):
                continue
            avatar_id = filename[len("qoe_"):-len(".json")]
            if not avatar_id:
                continue
            json_path = os.path.join(self.model_root, filename)
            if os.path.isfile(json_path):
                curves.append(self._load_curve(avatar_id, json_path))
        return curves

    def _load_curve(self, seq_name, json_path):
        with open(json_path) as f:
            profile = json.load(f)
        history = profile["history"]
        iters = np.array([item["iter"] for item in history], dtype=np.float32)
        values = np.array([item[self.metric] for item in history], dtype=np.float32)
        order = np.argsort(iters)
        return FittedQoECurve(
            seq_name, iters[order], values[order], self.fit_type, self.smoothing_window,
            enabled=self.enabled,
        )
