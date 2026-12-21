"""Resolve fixed placements in client order for both runtimes."""

import json
import re

from common.config import CONFIG_ROOT


FIXED_POLICIES = ("all-local", "self-edge", "peer-edge", "pers-edge", "all-edge")


def resolve_fixed_placements(mode, client_ids):
    """Return client-ID placements, or an empty mapping for dynamic policies."""
    client_ids = [str(client_id) for client_id in client_ids]
    if mode in FIXED_POLICIES:
        return dict.fromkeys(client_ids, mode)
    if not mode.startswith("mixed-"):
        return {}
    with (CONFIG_ROOT / "policy" / "mixed.json").open(encoding="utf-8") as stream:
        presets = json.load(stream)
    if re.fullmatch(r"mixed-\d+", mode) is None or mode not in presets:
        raise ValueError(f"unknown mixed policy: {mode}")
    placements = presets[mode]
    if not isinstance(placements, list) or not placements or any(
        placement not in FIXED_POLICIES for placement in placements
    ):
        raise ValueError(f"{mode} must contain only fixed placement modes")
    if len(client_ids) > len(placements):
        raise ValueError(
            f"{mode} supports at most {len(placements)} clients; got {len(client_ids)}"
        )
    return dict(zip(client_ids, placements))
