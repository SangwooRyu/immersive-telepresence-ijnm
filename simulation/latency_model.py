"""Pluggable latency contention models for work sharing within one node."""


def contention_multiplier(
    cfg,
    active_gpu_task_count: int,
    task_count_coeff: float | None = None,
) -> float:
    """Return the latency multiplier for a task starting on a busy node.

    The default model is intentionally simple and configurable: each GPU
    task already active on the node adds a small penalty. Replace this
    function when a more accurate queueing or hardware-specific model is
    available.
    """
    settings = cfg["simulation"]["profile"]["contention"]
    if not bool(settings["enabled"]):
        return 1.0

    task_count = max(0, int(active_gpu_task_count))
    # A fitted node-specific coefficient can be supplied by the profile
    # manager. Keep the shared config value as the backward-compatible
    # fallback for callers without node profile data.
    coefficient = (
        settings["task_count_coeff"]
        if task_count_coeff is None
        else task_count_coeff
    )
    multiplier = 1.0 + float(coefficient) * max(0, task_count - 1)
    return min(float(settings["max_multiplier"]), max(1.0, multiplier))
