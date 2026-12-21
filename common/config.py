"""Central configuration loading for every emulation runtime component."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "config"
DEFAULT_RUNTIME_CONFIG_PATH = CONFIG_ROOT / "default.yaml"
TASK_CONFIG_ROOT = CONFIG_ROOT / "tasks"


@dataclass(frozen=True)
class ClientConfig:
    """Dataset and identity settings for one emulation client."""

    client_id: str
    host: str
    avatar_id: str
    conda_env: str
    network_interface: str
    data_root: str


@dataclass(frozen=True)
class ServerConfig:
    """The server configuration shared by all clients in one experiment."""

    experiment_id: str
    edge: dict[str, Any]
    clients: tuple[ClientConfig, ...]
    session: dict[str, Any] = field(default_factory=dict)
    start_timeout_sec: float = 300.0


@dataclass(frozen=True)
class ClientRuntimeConfig:
    """All configuration selected for one client runtime."""

    defaults: dict[str, Any]
    server: ServerConfig
    client: ClientConfig


@dataclass(frozen=True)
class EdgeRuntimeConfig:
    """All configuration selected for the edge runtime."""

    defaults: dict[str, Any]
    server: ServerConfig
    host: str
    data_port: int
    default_config_path: Path | None = None


@dataclass(frozen=True)
class SessionRuntimeConfig:
    """All configuration selected for the session runtime."""

    defaults: dict[str, Any]
    server: ServerConfig
    host: str
    conda_env: str
    control_port: int
    session_port: int
    dashboard_port: int


@dataclass(frozen=True)
class LandmarkDetectionConfig:
    """Settings required by the landmark-detection task."""

    use_105_lmks: bool
    lmk_model: str
    mp_model_path: Path
    static_landmark_embedding_path_mp: Path
    warmup_iterations: int


@dataclass(frozen=True)
class FlameConfig:
    """Reusable FLAME model configuration."""

    flame_model_path: str
    static_landmark_embedding_path: str
    dynamic_landmark_embedding_path: str
    flame_mask_path: str
    flame_mesh_path: str
    shape_params: int
    expression_params: int
    batch_size: int
    uv_size: int
    use_face_contour: bool
    use_3D_translation: bool


@dataclass(frozen=True)
class DecaConfig:
    """Reusable DECA inference configuration."""

    use_tex: bool
    rasterizer_type: str
    extract_tex: bool

    def to_deca_config(self):
        """Build the YACS config required by the external DECA implementation."""
        from libs.deca.decalib.utils.config import get_cfg_defaults

        config = get_cfg_defaults()
        original_data = Path(config.deca_dir) / "data"
        model_data = PROJECT_ROOT / "models" / "deca_data"
        config.pretrained_modelpath = str(model_data / "deca_model.tar")
        for name, value in list(config.model.items()):
            if isinstance(value, str) and Path(value).is_relative_to(original_data):
                config.model[name] = str(model_data / Path(value).relative_to(original_data))
        config.model.flame_model_path = str(model_data / "FLAME2020" / "generic_model.pkl")
        config.model.use_tex = self.use_tex
        config.rasterizer_type = self.rasterizer_type
        config.model.extract_tex = self.extract_tex
        return config


@dataclass(frozen=True)
class MotionEstimationConfig:
    """Settings required by the motion-estimation task."""

    flame: FlameConfig
    deca: DecaConfig
    use_camera_check: bool
    warmup_iterations: int


@dataclass(frozen=True)
class PersonalizationConfig:
    """Learning settings for head-avatar personalization."""

    shs_lr: float
    scaling_lr: float
    rotation_lr: float
    opacity_lr: float
    deform_lr: float
    matting_variant: str
    matting_ckpt: Path
    window_size: int
    iterations_per_update: int
    warmup_iterations: int


@dataclass(frozen=True)
class RenderingConfig:
    """Output and quality-control settings for head-avatar rendering."""

    jpeg_quality: int
    use_qc: bool
    warmup_iterations: int


@dataclass(frozen=True)
class AvatarConfig:
    """Shared head-avatar settings for rendering and personalization."""

    flame: FlameConfig
    personalization: PersonalizationConfig
    rendering: RenderingConfig


def load_client_runtime_config(
    server_config_path: str | Path,
    client_id: str,
    default_config_path: str | Path = DEFAULT_RUNTIME_CONFIG_PATH,
) -> ClientRuntimeConfig:
    """Load runtime defaults and select one Client from a server configuration."""
    defaults = load_yaml_config(default_config_path)
    server = load_server_config(server_config_path)

    for client in server.clients:
        if client.client_id == client_id:
            return ClientRuntimeConfig(defaults=defaults, server=server, client=client)

    raise ValueError(
        f"Client {client_id!r} is not defined in {Path(server_config_path)}. "
        f"Available clients: {', '.join(client.client_id for client in server.clients)}"
    )


def load_edge_runtime_config(
    server_config_path: str | Path,
    default_config_path: str | Path = DEFAULT_RUNTIME_CONFIG_PATH,
) -> EdgeRuntimeConfig:
    """Load defaults and Edge's data endpoint from configuration."""
    defaults = load_yaml_config(default_config_path)
    server = load_server_config(server_config_path)
    edge = server.edge
    host = edge.get("host")
    data_port = edge.get("data_port")
    if not isinstance(host, str) or not host:
        raise ValueError("Edge requires a non-empty string 'host'")
    if not isinstance(data_port, int) or isinstance(data_port, bool) or not 0 < data_port < 65536:
        raise ValueError("Edge requires an integer 'data_port' between 1 and 65535")
    return EdgeRuntimeConfig(
        defaults=defaults,
        server=server,
        host=host,
        data_port=data_port,
        default_config_path=Path(default_config_path).resolve(),
    )


def load_session_runtime_config(
    server_config_path: str | Path,
    default_config_path: str | Path = DEFAULT_RUNTIME_CONFIG_PATH,
) -> SessionRuntimeConfig:
    """Load defaults and Session's control/session/dashboard endpoints."""
    defaults = load_yaml_config(default_config_path)
    server = load_server_config(server_config_path)
    session = server.session
    host = session.get("host")
    conda_env = session.get("conda_env")
    ports = {name: session.get(name) for name in ("control_port", "session_port", "dashboard_port")}
    if not isinstance(host, str) or not host:
        raise ValueError("Session requires a non-empty string 'host'")
    if not isinstance(conda_env, str) or not conda_env:
        raise ValueError("Session requires a non-empty string 'conda_env'")
    for name, port in ports.items():
        if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
            raise ValueError(f"Session requires an integer '{name}' between 1 and 65535")
    return SessionRuntimeConfig(
        defaults=defaults,
        server=server,
        host=host,
        conda_env=conda_env,
        control_port=ports["control_port"],
        session_port=ports["session_port"],
        dashboard_port=ports["dashboard_port"],
    )


def load_server_config(path: str | Path) -> ServerConfig:
    """Load an experiment's server configuration."""
    raw = _load_json(path)
    return _parse_server_config(raw, path)


def load_task_config(task_name: str) -> dict[str, Any]:
    """Load the YAML configuration owned by one pipeline task."""
    if not task_name or Path(task_name).name != task_name:
        raise ValueError("task name must be a single file-name component")
    return load_yaml_config(TASK_CONFIG_ROOT / f"{task_name}.yaml")


def load_landmark_detection_config() -> LandmarkDetectionConfig:
    """Load and validate the landmark-detection task configuration."""
    raw = load_task_config("landmark_detection")
    use_105_lmks = raw.get("use_105_lmks")
    lmk_model = raw.get("lmk_model")
    warmup_iterations = raw.get("warmup_iterations")
    if not isinstance(use_105_lmks, bool):
        raise ValueError("Landmark config requires boolean 'use_105_lmks'")
    if lmk_model != "mediapipe":
        raise ValueError("Landmark config currently supports only lmk_model='mediapipe'")
    if (
        not isinstance(warmup_iterations, int)
        or isinstance(warmup_iterations, bool)
        or warmup_iterations < 0
    ):
        raise ValueError("Landmark config requires non-negative integer 'warmup_iterations'")

    return LandmarkDetectionConfig(
        use_105_lmks=use_105_lmks,
        lmk_model=lmk_model,
        mp_model_path=_required_project_path(raw, "mp_model_path"),
        static_landmark_embedding_path_mp=_required_project_path(
            raw,
            "static_landmark_embedding_path_mp",
        ),
        warmup_iterations=warmup_iterations,
    )


def load_flame_config() -> FlameConfig:
    """Load and validate the reusable FLAME model configuration."""
    raw = load_task_config("flame")
    return FlameConfig(
        flame_model_path=str(_required_existing_project_path(raw, "flame_model_path")),
        static_landmark_embedding_path=str(
            _required_existing_project_path(raw, "static_landmark_embedding_path")
        ),
        dynamic_landmark_embedding_path=str(
            _required_existing_project_path(raw, "dynamic_landmark_embedding_path")
        ),
        flame_mask_path=str(_required_existing_project_path(raw, "flame_mask_path")),
        flame_mesh_path=str(_required_existing_project_path(raw, "flame_mesh_path")),
        shape_params=_required_positive_int(raw, "shape_params"),
        expression_params=_required_positive_int(raw, "expression_params"),
        batch_size=_required_positive_int(raw, "batch_size"),
        uv_size=_required_positive_int(raw, "uv_size"),
        use_face_contour=_required_bool(raw, "use_face_contour"),
        use_3D_translation=_required_bool(raw, "use_3D_translation"),
    )


def load_deca_config() -> DecaConfig:
    """Load and validate the reusable DECA inference configuration."""
    raw = load_task_config("deca")
    rasterizer_type = raw.get("rasterizer_type")
    if rasterizer_type != "pytorch3d":
        raise ValueError("DECA config currently supports only rasterizer_type='pytorch3d'")
    return DecaConfig(
        use_tex=_required_bool(raw, "use_tex"),
        rasterizer_type=rasterizer_type,
        extract_tex=_required_bool(raw, "extract_tex"),
    )


def load_motion_estimation_config() -> MotionEstimationConfig:
    """Load motion-estimation settings and their FLAME sub-configuration."""
    raw = load_task_config("motion_estimation")
    return MotionEstimationConfig(
        flame=load_flame_config(),
        deca=load_deca_config(),
        use_camera_check=_required_bool(raw, "use_camera_check"),
        warmup_iterations=_required_nonnegative_int(raw, "warmup_iterations"),
    )


def load_personalization_config() -> PersonalizationConfig:
    """Load head-avatar personalization settings."""
    raw = load_task_config("personalization")
    matting_variant = raw.get("matting_variant")
    if matting_variant not in {"mobilenetv3", "resnet50"}:
        raise ValueError(
            "Personalization config requires matting_variant='mobilenetv3' or 'resnet50'"
        )
    matting_ckpt_path = _required_project_path(raw, "matting_ckpt_path")
    if not matting_ckpt_path.is_dir():
        raise ValueError(f"Matting checkpoint directory does not exist: {matting_ckpt_path}")
    matting_ckpt = matting_ckpt_path / f"rvm_{matting_variant}.pth"
    if not matting_ckpt.is_file():
        raise ValueError(f"Matting checkpoint does not exist: {matting_ckpt}")
    return PersonalizationConfig(
        shs_lr=_required_positive_float(raw, "shs_lr"),
        scaling_lr=_required_positive_float(raw, "scaling_lr"),
        rotation_lr=_required_positive_float(raw, "rotation_lr"),
        opacity_lr=_required_positive_float(raw, "opacity_lr"),
        deform_lr=_required_positive_float(raw, "deform_lr"),
        matting_variant=matting_variant,
        matting_ckpt=matting_ckpt,
        window_size=_required_positive_int(raw, "window_size"),
        iterations_per_update=_required_positive_int(raw, "iterations_per_update"),
        warmup_iterations=_required_nonnegative_int(raw, "warmup_iterations"),
    )


def load_rendering_config() -> RenderingConfig:
    """Load head-avatar rendering settings."""
    raw = load_task_config("rendering")
    return RenderingConfig(
        jpeg_quality=_required_positive_int(raw, "jpeg_quality"),
        use_qc=_required_bool(raw, "use_qc"),
        warmup_iterations=_required_nonnegative_int(raw, "warmup_iterations"),
    )


def load_avatar_config() -> AvatarConfig:
    """Load shared avatar, personalization, and rendering settings."""
    return AvatarConfig(
        flame=load_flame_config(),
        personalization=load_personalization_config(),
        rendering=load_rendering_config(),
    )


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML object, resolving relative paths from the project root."""
    resolved_path = _resolve_project_path(path)
    try:
        data = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Configuration file does not exist: {resolved_path}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in configuration file {resolved_path}: {error}") from error

    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a YAML object: {resolved_path}")
    return data


def _load_json(path: str | Path) -> dict[str, Any]:
    resolved_path = _resolve_project_path(path)
    try:
        data = json.loads(resolved_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Configuration file does not exist: {resolved_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in configuration file {resolved_path}: {error}") from error

    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a JSON object: {resolved_path}")
    return data


def _resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _required_project_path(raw: dict[str, Any], key: str) -> Path:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Landmark config requires non-empty '{key}'")
    return _resolve_project_path(value)


def _required_existing_project_path(raw: dict[str, Any], key: str) -> Path:
    path = _required_project_path(raw, key)
    if not path.is_file():
        raise ValueError(f"FLAME config path does not exist: {path}")
    return path


def _required_positive_int(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"FLAME config requires positive integer '{key}'")
    return value


def _required_nonnegative_int(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Config requires non-negative integer '{key}'")
    return value


def _required_positive_float(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Config requires positive '{key}'")
    return float(value)


def _required_bool(raw: dict[str, Any], key: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"FLAME config requires boolean '{key}'")
    return value


def _parse_server_config(raw: dict[str, Any], source: str | Path) -> ServerConfig:
    experiment_id = _required_string(raw, "experiment_id", source)
    edge = raw.get("edge")
    session = raw.get("session")
    clients = raw.get("clients")

    if not isinstance(edge, dict):
        raise ValueError(f"Missing or invalid 'edge' object in {source}")
    if not isinstance(session, dict):
        raise ValueError(f"Missing or invalid 'session' object in {source}")
    if not isinstance(clients, list) or not clients:
        raise ValueError(f"Missing or empty 'clients' list in {source}")

    parsed_clients = tuple(_parse_client(item, source) for item in clients)
    client_ids = [client.client_id for client in parsed_clients]
    if len(client_ids) != len(set(client_ids)):
        raise ValueError(f"Duplicate client_id values in {source}")

    return ServerConfig(
        experiment_id=experiment_id,
        edge=dict(edge),
        clients=parsed_clients,
        session=dict(session),
        start_timeout_sec=_optional_positive_float(raw, "start_timeout_sec", 300.0, source),
    )


def _parse_client(raw: Any, source: str | Path) -> ClientConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"Each client entry must be an object in {source}")

    return ClientConfig(
        client_id=_required_string(raw, "client_id", source),
        host=_required_string(raw, "host", source),
        avatar_id=_required_string(raw, "avatar_id", source),
        conda_env=str(raw.get("conda_env", "vv-sim")),
        network_interface=str(raw.get("network_interface", "")),
        data_root=str(raw.get("data_root", "")),
    )


def _required_string(raw: dict[str, Any], key: str, source: str | Path) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing or invalid '{key}' in {source}")
    return value


def _optional_positive_float(
    raw: dict[str, Any],
    key: str,
    default: float,
    source: str | Path,
) -> float:
    value = raw.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Invalid positive '{key}' in {source}")
    return float(value)
