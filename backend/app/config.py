"""Cấu hình backend, đọc từ biến môi trường (không cần thư viện ngoài).

Biến môi trường                 Mặc định
PHISH_MODEL_DIR                 models/canon_aug
PHISH_MODEL_KIND                ensemble        (ensemble | cnn)
PHISH_DATABASE_URL              postgresql+psycopg://phishing:phishing_dev@127.0.0.1:5432/phishing
PHISH_CORS_ORIGINS              (rỗng = không bật CORS); nhiều origin cách nhau bằng dấu phẩy
PHISH_HISTORY_DEFAULT_LIMIT     50
PHISH_HISTORY_MAX_LIMIT         200
PHISH_MAX_BODY_BYTES            16384
PHISH_FRONTEND_DIR              frontend        (bỏ qua nếu thư mục không có index.html)
PHISH_LOG_LEVEL                 INFO

Mật khẩu mặc định chỉ dùng cho PostgreSQL chạy bằng docker-compose.yml của dự án, cổng chỉ mở
trên 127.0.0.1. Khi triển khai ở nơi khác phải đặt PHISH_DATABASE_URL riêng.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATABASE_URL = "postgresql+psycopg://phishing:phishing_dev@127.0.0.1:5432/phishing"


def _int_env(name: str, default: int, minimum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} phải ≥ {minimum}, nhận {value}")
    return value


def _path_env(name: str, default: str) -> Path:
    p = Path(os.environ.get(name) or default)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    model_dir: Path = PROJECT_ROOT / "models" / "canon_aug"
    model_kind: str = "ensemble"
    database_url: str = DEFAULT_DATABASE_URL
    cors_origins: tuple[str, ...] = ()
    history_default_limit: int = 50
    history_max_limit: int = 200
    max_body_bytes: int = 16384
    frontend_dir: Path | None = PROJECT_ROOT / "frontend"
    log_level: str = "INFO"

    def __post_init__(self):
        if self.model_kind not in ("ensemble", "cnn"):
            raise ValueError(f"PHISH_MODEL_KIND phải là ensemble hoặc cnn, nhận {self.model_kind!r}")
        if not 1 <= self.history_default_limit <= self.history_max_limit:
            raise ValueError("Cần 1 ≤ PHISH_HISTORY_DEFAULT_LIMIT ≤ PHISH_HISTORY_MAX_LIMIT")

    @classmethod
    def from_env(cls) -> "Settings":
        origins = tuple(o.strip() for o in os.environ.get("PHISH_CORS_ORIGINS", "").split(",") if o.strip())
        return cls(
            model_dir=_path_env("PHISH_MODEL_DIR", "models/canon_aug"),
            model_kind=os.environ.get("PHISH_MODEL_KIND", "ensemble").strip().lower(),
            database_url=os.environ.get("PHISH_DATABASE_URL") or DEFAULT_DATABASE_URL,
            cors_origins=origins,
            history_default_limit=_int_env("PHISH_HISTORY_DEFAULT_LIMIT", 50, 1),
            history_max_limit=_int_env("PHISH_HISTORY_MAX_LIMIT", 200, 1),
            max_body_bytes=_int_env("PHISH_MAX_BODY_BYTES", 16384, 1024),
            frontend_dir=_path_env("PHISH_FRONTEND_DIR", "frontend"),
            log_level=os.environ.get("PHISH_LOG_LEVEL", "INFO").upper(),
        )
