"""Machine-wide resource snapshots for emulation telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import warnings

import psutil


MB = 1024 * 1024
BITS_PER_MEGABIT = 1_000_000


def bytes_per_window_to_mbps(num_bytes: int | float, window_sec: float) -> float:
    """Convert application payload bytes observed in a window to Mbps."""
    return float(num_bytes) * 8.0 / max(float(window_sec), 1e-6) / BITS_PER_MEGABIT


@dataclass(frozen=True)
class MachineResourceSnapshot:
    """Instantaneous host resource usage, matching the legacy telemetry units."""

    timestamp_ms: int
    cpu_util: float
    ram_used_mb: float
    ram_total_mb: float
    gpu_util: float
    vram_used_mb: float
    vram_total_mb: float
    gpu_available: bool
    source: str

    def to_dict(self) -> dict[str, float | bool | str | int]:
        return asdict(self)


class MachineResourceMonitor:
    """Sample CPU/RAM through psutil and one selected GPU through NVML."""

    def __init__(self) -> None:
        self._nvml = None
        self._gpu_handles: list[object] = []
        self._nvml_error = ""
        self._init_nvml()
        # Prime psutil so the first non-blocking CPU reading is meaningful.
        psutil.cpu_percent(interval=None)

    def snapshot(self, timestamp_ms: int) -> MachineResourceSnapshot:
        memory = psutil.virtual_memory()
        gpu = self._gpu_snapshot()
        return MachineResourceSnapshot(
            timestamp_ms=int(timestamp_ms),
            cpu_util=float(psutil.cpu_percent(interval=None)),
            ram_used_mb=float(memory.used / MB),
            ram_total_mb=float(memory.total / MB),
            gpu_util=float(gpu["gpu_util"]),
            vram_used_mb=float(gpu["vram_used_mb"]),
            vram_total_mb=float(gpu["vram_total_mb"]),
            gpu_available=bool(gpu["gpu_available"]),
            source=str(gpu["source"]),
        )

    def _init_nvml(self) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            count = pynvml.nvmlDeviceGetCount()
            self._gpu_handles = [
                pynvml.nvmlDeviceGetHandleByIndex(index)
                for index in self._selected_gpu_indices(pynvml, count)
            ]
        except Exception as exc:
            self._nvml = None
            self._gpu_handles = []
            self._nvml_error = str(exc)

    @staticmethod
    def _selected_gpu_indices(pynvml, count: int) -> list[int]:
        selection = os.environ.get("VV_GPU_INDEX", "").strip()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if selection:
            return [int(selection)]
        if visible and visible != "-1":
            first = visible.split(",")[0].strip()
            if first.isdigit():
                return [int(first)]
            if first:
                for index in range(count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                    uuid = pynvml.nvmlDeviceGetUUID(handle)
                    if (uuid.decode() if isinstance(uuid, bytes) else uuid) == first:
                        return [index]
        return [0] if count else []

    def _gpu_snapshot(self) -> dict[str, float | bool | str]:
        if self._nvml is None or not self._gpu_handles:
            source = "nvidia-ml-py_unavailable"
            if self._nvml_error:
                source = f"{source}:{self._nvml_error}"
            return {
                "gpu_util": 0.0,
                "vram_used_mb": 0.0,
                "vram_total_mb": 0.0,
                "gpu_available": False,
                "source": source,
            }
        try:
            utils = []
            vram_used_mb = 0.0
            vram_total_mb = 0.0
            for handle in self._gpu_handles:
                utils.append(float(self._nvml.nvmlDeviceGetUtilizationRates(handle).gpu))
                memory = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                vram_used_mb += float(memory.used / MB)
                vram_total_mb += float(memory.total / MB)
            return {
                "gpu_util": sum(utils) / len(utils),
                "vram_used_mb": vram_used_mb,
                "vram_total_mb": vram_total_mb,
                "gpu_available": True,
                "source": "nvidia-ml-py",
            }
        except Exception as exc:
            return {
                "gpu_util": 0.0,
                "vram_used_mb": 0.0,
                "vram_total_mb": 0.0,
                "gpu_available": False,
                "source": f"nvidia-ml-py_error:{exc}",
            }
