"""Transport-neutral messages exchanged over the emulation stream."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping


def now_ms() -> int:
    """Return the current Unix timestamp in milliseconds."""
    return time.time_ns() // 1_000_000


def new_message_id() -> str:
    """Create an opaque identifier suitable for correlating stream messages."""
    return uuid.uuid4().hex


@dataclass(frozen=True)
class StreamMessage:
    """One logical message in a client-edge bidirectional stream.

    ``message_type`` names the application event (for example,
    ``"frame.offload"`` or ``"task.result"``).  The protocol deliberately
    leaves those event names open until each flow is introduced.  ``payload``
    may contain normal JSON-compatible values as well as bytes,
    NumPy arrays, or tensors; :mod:`emulation.common.serialization` preserves
    the latter as binary fields.
    """

    message_type: str
    sender_id: str
    session_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    message_id: str = field(default_factory=new_message_id)
    created_at_ms: int = field(default_factory=now_ms)
    reply_to: str = ""

    def __post_init__(self) -> None:
        if not self.message_type:
            raise ValueError("message_type must not be empty")
        if not self.sender_id:
            raise ValueError("sender_id must not be empty")
        if not self.session_id:
            raise ValueError("session_id must not be empty")
        if not isinstance(self.payload, dict):
            raise TypeError("payload must be a dict")

    def to_dict(self) -> dict[str, Any]:
        """Return the wire metadata shape consumed by the binary serializer."""
        return {
            "message_id": self.message_id,
            "message_type": self.message_type,
            "sender_id": self.sender_id,
            "session_id": self.session_id,
            "created_at_ms": self.created_at_ms,
            "reply_to": self.reply_to,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StreamMessage":
        """Build a message from decoded wire metadata."""
        payload = data.get("payload", {})
        if not isinstance(payload, dict):
            raise TypeError("payload must be an object")
        return cls(
            message_id=str(data.get("message_id") or new_message_id()),
            message_type=str(data.get("message_type", "")),
            sender_id=str(data.get("sender_id", "")),
            session_id=str(data.get("session_id", "")),
            created_at_ms=int(data.get("created_at_ms", now_ms())),
            reply_to=str(data.get("reply_to", "")),
            payload=payload,
        )
