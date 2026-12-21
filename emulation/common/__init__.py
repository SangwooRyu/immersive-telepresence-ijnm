"""Shared utilities for emulation runtimes."""

from .latest_queue import LatestFrameQueue
from .messages import StreamMessage, new_message_id, now_ms
from .serialization import MessageDecodeError, decode_message, encode_message

__all__ = [
    "LatestFrameQueue",
    "MessageDecodeError",
    "StreamMessage",
    "decode_message",
    "encode_message",
    "new_message_id",
    "now_ms",
]
