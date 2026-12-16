"""Centralized environment variable and `.env` configuration loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

SUPPORTED_LANGS: tuple[str, ...] = ("zh-Hant", "zh-Hans", "en", "ja", "ko")


def find_project_env() -> Path | None:
    """Locate `.env` in current working directory or project root."""
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        return cwd_env
    root_env = Path(__file__).resolve().parents[2] / ".env"
    if root_env.is_file():
        return root_env
    return None


def load_project_env(env_path: str | Path | None = None, override: bool = False) -> Path | None:
    """Load environment variables from `.env` if present.

    Explicit process/shell environment variables take precedence unless `override=True`.
    """
    target = Path(env_path) if env_path is not None else find_project_env()
    if target is None or not target.is_file():
        return None
    load_dotenv(dotenv_path=target, override=override)
    return target


def env_str(key: str, default: str = "") -> str:
    val = os.environ.get(key)
    if val is None or val.strip() == "":
        return default
    return val.strip()


def env_optional_str(key: str) -> str | None:
    val = os.environ.get(key)
    if val is None or val.strip() == "":
        return None
    return val.strip()


def env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings resolved from environment variables and `.env`."""

    host: str
    port: int
    mcp_transport: Literal["stdio", "streamable-http", "sse"]
    mcp_host: str
    mcp_port: int
    api_url: str
    lang: str
    adb_serial: str | None
    capture_size: str
    capture_fps: float
    db_path: str
    meta_dir: str
    teams_path: str
    roi_path: str | None
    llm_config_path: str | None


def get_settings() -> AppSettings:
    """Build current `AppSettings` snapshot from `os.environ`."""
    host = env_str("POKE_HELPER_HOST", "127.0.0.1")
    port = env_int("POKE_HELPER_PORT", 8765)
    raw_transport = env_str("POKE_HELPER_MCP_TRANSPORT", "stdio")
    mcp_transport: Literal["stdio", "streamable-http", "sse"] = (
        raw_transport if raw_transport in ("stdio", "streamable-http", "sse") else "stdio"  # type: ignore[assignment]
    )
    mcp_host = env_str("POKE_HELPER_MCP_HOST", "127.0.0.1")
    mcp_port = env_int("POKE_HELPER_MCP_PORT", 8766)
    api_url = env_str("POKE_HELPER_API_URL", f"http://127.0.0.1:{port}")
    raw_lang = env_str("POKE_HELPER_LANG", "zh-Hant")
    lang = raw_lang if raw_lang in SUPPORTED_LANGS else "zh-Hant"
    return AppSettings(
        host=host,
        port=port,
        mcp_transport=mcp_transport,
        mcp_host=mcp_host,
        mcp_port=mcp_port,
        api_url=api_url,
        lang=lang,
        adb_serial=env_optional_str("POKE_HELPER_ADB_SERIAL"),
        capture_size=env_str("POKE_HELPER_CAPTURE_SIZE", "1600x720"),
        capture_fps=env_float("POKE_HELPER_CAPTURE_FPS", 2.0),
        db_path=env_str("POKE_HELPER_DB_PATH", "data/battles.db"),
        meta_dir=env_str("POKE_HELPER_META_DIR", "data/meta_cache"),
        teams_path=env_str("POKE_HELPER_TEAMS_PATH", "data/teams.json"),
        roi_path=env_optional_str("POKE_HELPER_ROI_PATH"),
        llm_config_path=env_optional_str("POKE_HELPER_LLM_CONFIG_PATH"),
    )
