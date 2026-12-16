from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from poke_helper.assistant.llm_advisor import OpenAIMcpCoach
from poke_helper.config import get_settings, load_project_env
from poke_helper.ui.server import create_app


@pytest.fixture(autouse=True)
def _restore_poke_helper_env():
    before = {k: v for k, v in os.environ.items() if k.startswith("POKE_HELPER_")}
    try:
        yield
    finally:
        for k in list(os.environ.keys()):
            if k.startswith("POKE_HELPER_"):
                os.environ.pop(k, None)
        os.environ.update(before)


def test_load_project_env_and_app_settings(tmp_path: Path) -> None:
    for k in list(os.environ.keys()):
        if k.startswith("POKE_HELPER_"):
            os.environ.pop(k, None)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "POKE_HELPER_HOST=0.0.0.0",
                "POKE_HELPER_PORT=9123",
                "POKE_HELPER_MCP_TRANSPORT=streamable-http",
                "POKE_HELPER_MCP_HOST=0.0.0.0",
                "POKE_HELPER_MCP_PORT=9124",
                "POKE_HELPER_LANG=ja",
                "POKE_HELPER_CAPTURE_FPS=3.5",
                "POKE_HELPER_ADB_SERIAL=emulator-5554",
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_project_env(env_file, override=True)
    assert loaded == env_file

    s = get_settings()
    assert s.host == "0.0.0.0"
    assert s.port == 9123
    assert s.mcp_transport == "streamable-http"
    assert s.mcp_host == "0.0.0.0"
    assert s.mcp_port == 9124
    assert s.api_url == "http://127.0.0.1:9123"
    assert s.lang == "ja"
    assert s.capture_fps == 3.5
    assert s.adb_serial == "emulator-5554"


def test_llm_config_layered_env_and_yaml_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKE_HELPER_LLM_ENABLED", "true")
    monkeypatch.setenv("POKE_HELPER_LLM_BASE_URL", "http://0.0.0.0:11434/v1")
    monkeypatch.setenv("POKE_HELPER_LLM_API_KEY", "sk-env-secret-1234")
    monkeypatch.setenv("POKE_HELPER_LLM_MODEL", "qwen2.5:14b")
    monkeypatch.setenv("POKE_HELPER_LLM_TEMPERATURE", "0.4")

    cfg_path = tmp_path / "llm_config.local.yaml"
    coach = OpenAIMcpCoach(config_path=cfg_path)
    assert coach.config.enabled is True
    assert coach.config.base_url == "http://0.0.0.0:11434/v1"
    assert coach.config.api_key == "sk-env-secret-1234"
    assert coach.config.model == "qwen2.5:14b"
    assert coach.config.temperature == 0.4

    # Local YAML overrides model/enabled while keeping env api_key if YAML has none
    cfg_path.write_text("enabled: false\nmodel: gpt-4o-mini\napi_key: ''\n", encoding="utf-8")
    coach2 = OpenAIMcpCoach(config_path=cfg_path)
    assert coach2.config.enabled is False
    assert coach2.config.model == "gpt-4o-mini"
    assert coach2.config.api_key == "sk-env-secret-1234"


def test_create_app_uses_env_paths_and_mcp_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKE_HELPER_DB_PATH", str(tmp_path / "env_battles.db"))
    monkeypatch.setenv("POKE_HELPER_META_DIR", str(tmp_path / "env_meta"))
    monkeypatch.setenv("POKE_HELPER_TEAMS_PATH", str(tmp_path / "env_teams.json"))
    monkeypatch.setenv("POKE_HELPER_LLM_CONFIG_PATH", str(tmp_path / "env_llm.yaml"))
    monkeypatch.setenv("POKE_HELPER_MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("POKE_HELPER_MCP_PORT", "8899")
    monkeypatch.setenv("POKE_HELPER_LANG", "en")

    app = create_app()
    client = TestClient(app)

    status = client.get("/api/status").json()
    assert status["lang"] == "en"

    info = client.get("/api/mcp/info").json()
    assert info["bind_host"] == "0.0.0.0"
    assert "--host 0.0.0.0 --port 8899" in info["http_command"]
    assert info["http_url"] == "http://127.0.0.1:8899/mcp"
