"""Binary-preserving serialization for :class:`StreamMessage`.

The gRPC generated code will serialize ``StreamEnvelope`` later.  These
helpers already define its byte representation, making the wire codec easy to
test without starting a gRPC server.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from .messages import StreamMessage


class MessageDecodeError(ValueError):
    """Raised when an encoded stream message cannot be reconstructed."""


def encode_message(message: StreamMessage) -> bytes:
    """Serialize a message while keeping bytes and arrays in binary fields."""
    metadata, binary_fields = _extract_binary_fields(message.to_dict())
    envelope = StreamEnvelope()
    envelope.metadata_json = _json_dumps(metadata)
    for binary_field in binary_fields:
        field = envelope.binary_fields.add()
        field.path = binary_field["path"]
        field.data = binary_field["data"]
        field.encoding = binary_field["encoding"]
        field.dtype = binary_field.get("dtype", "")
        field.shape.extend(binary_field.get("shape", ()))
    return envelope.SerializeToString()


def decode_message(data: bytes) -> StreamMessage:
    """Deserialize bytes produced by :func:`encode_message`."""
    try:
        envelope = StreamEnvelope.FromString(data)
        metadata = _json_loads(envelope.metadata_json)
        for field in envelope.binary_fields:
            _put_json_pointer(
                metadata,
                field.path,
                _decode_binary_field(field.data, field.encoding, field.dtype, list(field.shape)),
            )
        return StreamMessage.from_dict(metadata)
    except (TypeError, ValueError, KeyError, IndexError) as error:
        raise MessageDecodeError("invalid stream message") from error


def _build_envelope_types():
    descriptor = descriptor_pb2.FileDescriptorProto(
        name="emulation/common/streaming.proto",
        package="emulation.communication",
    )
    binary_field = descriptor.message_type.add(name="BinaryField")
    _add_field(binary_field, "path", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _add_field(binary_field, "data", 2, descriptor_pb2.FieldDescriptorProto.TYPE_BYTES)
    _add_field(binary_field, "encoding", 3, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _add_field(binary_field, "dtype", 4, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _add_field(binary_field, "shape", 5, descriptor_pb2.FieldDescriptorProto.TYPE_INT64, repeated=True)

    envelope = descriptor.message_type.add(name="StreamEnvelope")
    _add_field(
        envelope,
        "metadata_json",
        1,
        descriptor_pb2.FieldDescriptorProto.TYPE_BYTES,
    )
    _add_field(
        envelope,
        "binary_fields",
        2,
        descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        type_name=".emulation.communication.BinaryField",
        repeated=True,
    )
    pool = descriptor_pool.Default()
    try:
        pool.Add(descriptor)
    except TypeError:
        # The default pool is shared. The descriptor is already present when
        # this module is reloaded in an interactive process.
        pass
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("emulation.communication.StreamEnvelope"))


def _add_field(message, name: str, number: int, field_type: int, *, type_name: str = "", repeated: bool = False) -> None:
    field = message.field.add(name=name, number=number, type=field_type)
    field.label = (
        descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
        if repeated
        else descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    )
    if type_name:
        field.type_name = type_name


StreamEnvelope = _build_envelope_types()


def _extract_binary_fields(value: Any, path: str = "") -> tuple[Any, list[dict[str, Any]]]:
    if isinstance(value, Mapping):
        metadata: dict[str, Any] = {}
        binary_fields: list[dict[str, Any]] = []
        for key, item in value.items():
            child, fields = _extract_binary_fields(item, _join_pointer(path, str(key)))
            metadata[str(key)] = child
            binary_fields.extend(fields)
        return metadata, binary_fields
    if isinstance(value, (list, tuple)):
        metadata = []
        binary_fields = []
        for index, item in enumerate(value):
            child, fields = _extract_binary_fields(item, _join_pointer(path, str(index)))
            metadata.append(child)
            binary_fields.extend(fields)
        return metadata, binary_fields
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None, [{"path": path, "data": bytes(value), "encoding": "bytes"}]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("object arrays cannot be sent as binary fields")
        array = np.ascontiguousarray(value)
        return None, [{
            "path": path,
            "data": array.tobytes(),
            "encoding": "ndarray",
            "dtype": array.dtype.str,
            "shape": array.shape,
        }]
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return _extract_binary_fields(value.detach().cpu().numpy(), path)
    return value, []


def _decode_binary_field(data: bytes, encoding: str, dtype: str, shape: list[int]) -> Any:
    if encoding == "bytes":
        return data
    if encoding == "ndarray":
        if not dtype:
            raise ValueError("ndarray binary field is missing dtype")
        return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).copy()
    raise ValueError(f"unsupported binary field encoding: {encoding!r}")


def _json_dumps(data: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TypeError("message metadata must be JSON-compatible") from error


def _json_loads(data: bytes) -> dict[str, Any]:
    value = json.loads(data.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("message metadata must be an object")
    return value


def _join_pointer(path: str, part: str) -> str:
    escaped = part.replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}"


def _put_json_pointer(root: dict[str, Any], path: str, value: Any) -> None:
    if not path.startswith("/"):
        raise ValueError("binary field path must be a JSON Pointer")
    parts = [_unescape_pointer(part) for part in path[1:].split("/")]
    current: Any = root
    for part in parts[:-1]:
        current = current[int(part)] if isinstance(current, list) else current[part]
    final_part = parts[-1]
    if isinstance(current, list):
        current[int(final_part)] = value
    else:
        current[final_part] = value


def _unescape_pointer(part: str) -> str:
    return part.replace("~1", "/").replace("~0", "~")
