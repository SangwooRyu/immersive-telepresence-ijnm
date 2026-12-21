"""Shared joint placement-action definitions for simulation and emulation."""

from __future__ import annotations

import numpy as np


JOINT_ACTION_SIZE = 27
KEEP_ACTION = 1
JOINT_KEEP_ACTION = 13
ACTION_MASK_KEY = "valid_action_mask"


def valid_action_mask(
    placement: tuple[tuple[int, int], ...],
    cooldowns: tuple[bool, ...] = (False, False, False),
) -> np.ndarray:
    """Build a joint mask from (edge_count, total_count) for self/peer/pers.

    Both runtimes translate their placement into these three count pairs.
    Keep is always valid; a loop in cooldown permits only keep.
    """
    if len(placement) != 3:
        raise ValueError("placement must contain self, peer, and personalization counts")
    if len(cooldowns) != 3:
        raise ValueError("cooldowns must contain self, peer, and personalization flags")
    valid = []
    for (edge, total), locked in zip(placement, cooldowns):
        if not isinstance(edge, (int, np.integer)) or not isinstance(total, (int, np.integer)):
            raise ValueError("placement counts must be integers")
        if not 0 <= edge <= total:
            raise ValueError("placement counts must satisfy 0 <= edge_count <= total_count")
        valid.append(np.array([edge > 0 and not locked, True, edge < total and not locked]))
    return (valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :]).reshape(-1)


def decode_joint_action(action: int) -> tuple[int, int, int]:
    """Decode one base-3 action into self, peer, and personalization actions."""
    action = int(action)
    if not 0 <= action < JOINT_ACTION_SIZE:
        raise ValueError(f"joint action must be in [0, {JOINT_ACTION_SIZE - 1}], got {action}")
    return action // 9, (action // 3) % 3, action % 3


def encode_joint_action(
    self_action: int,
    peer_action: int,
    personalization_action: int,
) -> int:
    """Encode three reduce/keep/expand actions into one joint action."""
    actions = (self_action, peer_action, personalization_action)
    if not all(action in (0, 1, 2) for action in actions):
        raise ValueError("joint action components must be 0, 1, or 2")
    return self_action * 9 + peer_action * 3 + personalization_action
