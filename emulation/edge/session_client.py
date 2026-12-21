"""Persistent Edge-to-Session motion stream connection."""

from __future__ import annotations

from collections.abc import Iterator
import queue
import threading

import grpc

from emulation.common import LatestFrameQueue, StreamMessage, decode_message, encode_message
from emulation.common.rpc_names import GRPC_OPTIONS, SESSION_SERVICE


class EdgeSessionConnection:
    """Maintain one Edge-initiated bidi stream to Session."""

    def __init__(
        self,
        target: str,
        experiment_id: str,
        stream_queue_maxsize: int,
        stream_method: str = "MotionStream",
        open_message_type: str = "stream.open.edge_motion",
    ) -> None:
        self.target = target
        self.experiment_id = experiment_id
        self._stream_method = stream_method
        self._open_message_type = open_message_type
        self._outbox: LatestFrameQueue[StreamMessage | None] = LatestFrameQueue(stream_queue_maxsize)
        self._inbox: queue.Queue[StreamMessage] = queue.Queue()
        self._channel: grpc.Channel | None = None
        self._responses = None
        self._receiver: threading.Thread | None = None
        self.is_connected = False

    def start(self, timeout: float = 5.0) -> None:
        if self.is_connected:
            return
        channel = grpc.insecure_channel(self.target, options=GRPC_OPTIONS)
        try:
            grpc.channel_ready_future(channel).result(timeout=timeout)
            call = channel.stream_stream(
                f"/{SESSION_SERVICE}/{self._stream_method}",
                request_serializer=encode_message,
                response_deserializer=decode_message,
            )
            self._channel = channel
            self._responses = call(self._requests())
            self._receiver = threading.Thread(target=self._receive, daemon=True)
            self._receiver.start()
            self._outbox.put_control(_message(self._open_message_type, self.experiment_id))
            self.is_connected = True
        except Exception:
            self.stop()
            raise

    def send(self, message: StreamMessage) -> None:
        if self._channel is None:
            raise RuntimeError("Edge-to-Session motion stream is not open")
        self._outbox.put_latest(message)

    def send_control(self, message: StreamMessage) -> None:
        """Send a reliable lifecycle or synchronization message to Session."""
        if self._channel is None:
            raise RuntimeError("Edge-to-Session motion stream is not open")
        self._outbox.put_control(message)

    def receive(self, timeout: float | None = None) -> StreamMessage:
        """Return a message independently sent by Session."""
        return self._inbox.get(timeout=timeout)

    def stop(self) -> None:
        self.is_connected = False
        self._outbox.put_control(None)
        if self._responses is not None:
            self._responses.cancel()
        if self._receiver is not None:
            self._receiver.join(timeout=1.0)
        if self._channel is not None:
            self._channel.close()
        self._channel = None
        self._responses = None
        self._receiver = None

    def _requests(self) -> Iterator[StreamMessage]:
        while True:
            message = self._outbox.get()
            if message is None:
                return
            yield message

    def _receive(self) -> None:
        try:
            for message in self._responses:
                self._inbox.put(message)
        except grpc.RpcError:
            pass


def _message(message_type: str, session_id: str) -> StreamMessage:
    return StreamMessage(
        message_type=message_type,
        sender_id="edge",
        session_id=session_id,
    )
