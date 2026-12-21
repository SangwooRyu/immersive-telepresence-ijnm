"""Stable gRPC service and method names shared by Edge and Client."""

MAX_MESSAGE_BYTES = 64 * 1024 * 1024
GRPC_OPTIONS = (
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
)

CONTROL_SERVICE = "emulation.communication.EdgeControlService"
SESSION_SERVICE = "emulation.communication.EdgeSessionService"
DATA_SERVICE = "emulation.communication.EdgeDataService"
DATA_CONTROL_SERVICE = "emulation.communication.EdgeDataControlService"
