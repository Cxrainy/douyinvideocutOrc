"""Application settings loaded exclusively from environment variables.

The repository contains zero secrets. Every value below must be supplied by
the runtime environment (for local development, via a git-ignored .env file).
Variable names match .env.example.
"""

import os
from dataclasses import dataclass
from functools import lru_cache

DEFAULT_ALLOWED_EXTENSIONS = ("mp4", "mov", "m4v", "webm")
DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
DEFAULT_ANALYSIS_MODEL_NAME = "gemini-4-argon"


SCENE_DETECTION_THRESHOLD_DEFAULT = 20
SCENE_DETECTION_THRESHOLD_MIN = 1
SCENE_DETECTION_THRESHOLD_MAX = 100


def parse_scene_detection_threshold(raw: object) -> int:
    if raw is None or isinstance(raw, bool):
        return SCENE_DETECTION_THRESHOLD_DEFAULT
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return SCENE_DETECTION_THRESHOLD_DEFAULT
    if not SCENE_DETECTION_THRESHOLD_MIN <= value <= SCENE_DETECTION_THRESHOLD_MAX:
        return SCENE_DETECTION_THRESHOLD_DEFAULT
    return value


def read_scene_detection_threshold() -> int:
    return parse_scene_detection_threshold(os.environ.get("SCENE_DETECTION_THRESHOLD"))


class ConfigError(RuntimeError):
    """Raised when a required environment variable is missing."""


def _read_str(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _read_required(name: str) -> str:
    value = _read_str(name)
    if value is None:
        raise ConfigError(
            f"缺少必需的环境变量 {name}，请在 .env 或运行环境中配置后重试。"
        )
    return value


def _read_int(name: str, default: int, minimum: int = 1) -> int:
    raw = _read_str(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"环境变量 {name} 必须是整数，当前值为 {raw!r}。") from exc
    if value < minimum:
        raise ConfigError(f"环境变量 {name} 不能小于 {minimum}。")
    return value


def _read_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _read_str(name)
    if raw is None:
        return default
    items = tuple(item.strip().lower() for item in raw.split(",") if item.strip())
    return items or default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # Infrastructure (built from parts so .env.example stays the contract)
    postgres_url: str
    redis_url: str

    # Analysis model provider (user supplied, no defaults for secrets)
    analysis_model_base_url: str
    analysis_model_api_key: str
    analysis_model_name: str

    # Upload limits
    max_upload_size_mb: int
    scene_detection_threshold: int
    allowed_video_extensions: tuple[str, ...]

    # CORS
    cors_allow_origins: tuple[str, ...]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from the environment. Result is cached per process."""
    pg_user = _read_required("POSTGRES_USER")
    pg_password = _read_required("POSTGRES_PASSWORD")
    pg_db = _read_required("POSTGRES_DB")
    pg_host = _read_str("POSTGRES_HOST", "postgres")
    pg_port = _read_int("POSTGRES_PORT", default=5432)
    postgres_url = f"postgresql://{pg_user}:{pg_password}@{pg_host}:{pg_port}/{pg_db}"
    return Settings(
        postgres_url=postgres_url,
        redis_url=_read_required("REDIS_URL"),
        analysis_model_base_url=_read_required("OPENAI_BASE_URL"),
        analysis_model_api_key=_read_required("OPENAI_API_KEY"),
        analysis_model_name=_read_str("OPENAI_MODEL", DEFAULT_ANALYSIS_MODEL_NAME),
        max_upload_size_mb=_read_int("MAX_UPLOAD_SIZE_MB", default=2048),
        scene_detection_threshold=read_scene_detection_threshold(),
        allowed_video_extensions=_read_csv(
            "ALLOWED_VIDEO_EXTENSIONS", DEFAULT_ALLOWED_EXTENSIONS
        ),
        cors_allow_origins=_read_csv("CORS_ALLOW_ORIGINS", DEFAULT_CORS_ORIGINS),
    )
