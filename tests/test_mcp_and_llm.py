from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from poke_helper.assistant.advisor import BattleAdvisor
from poke_helper.assistant.llm_advisor import OpenAIMcpCoach
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import get_pokedex_db
from poke_helper.mcp_server import (
    ToolContext,
    create_mcp_server,
    dispatch_mcp_tool,
    get_openai_tool_schemas,
)
from poke_helper.state.models import BattleSession, FieldState, PokemonBattleState
from poke_helper.state.storage import BattleStorage
from poke_helper.state.team_store import StatBlock, TeamStore, UserPokemonBuild, UserTeam
from poke_helper.ui.server import create_app


def _make_sample_ctx(tmp_path: Path) -> ToolContext:
    db = get_pokedex_db()
    meta = MetaStatsStore(cache_dir=tmp_path / "empty_meta", db=db)
    team_store = TeamStore(path=tmp_path / "teams.json", db=db)
    team = UserTeam(
        team_id="test_team_1",
        name="測試雙打",
        format="doubles",
        members=[
            UserPokemonBuild(
                slot=1,
                species="烈咬陸鯊",
                item="生命寶珠",
                ability="粗糙皮膚",
                nature="內斂",
                moves=["大地之力", "流沙深淵", "龍星群", "守住"],
                stats=StatBlock(hp=200, atk=135, def_stat=115, spa=143, spd=105, spe=141),
            ),
            UserPokemonBuild(
                slot=2,
                species="班基拉斯",
                item="突擊背心",
                ability="揚沙",
                nature="固執",
                moves=["岩崩", "拍落", "踢倒", "太晶爆發"],
                stats=StatBlock(hp=207, atk=204, def_stat=132, spa=103, spd=120, spe=81),
            ),
        ],
    )
    team_store.upsert_team(team, activate=True)

    storage = BattleStorage(db_path=tmp_path / "battles.db")
    sess = BattleSession(
        session_id="sess_mcp_01",
        format="doubles",
        turn=2,
        phase="command",
        field=FieldState(weather="Sandstorm", weather_turns="4"),
        player_team={
            "烈咬陸鯊": PokemonBattleState(
                name="烈咬陸鯊",
                side="player",
                is_active=True,
                hp_current=200,
                hp_max=200,
                hp_pct=100.0,
                item="生命寶珠",
                ability="粗糙皮膚",
                nature="內斂",
                exact_stats={"hp": 200, "atk": 135, "def": 115, "spa": 143, "spd": 105, "spe": 141},
            ),
        },
        opponent_team={
            "熾焰咆哮虎": PokemonBattleState(
                name="熾焰咆哮虎",
                side="opponent",
                is_active=True,
                hp_pct=88.0,
                ability="威嚇",
            ),
        },
        player_active="烈咬陸鯊",
        player_actives=["烈咬陸鯊"],
        opponent_active="熾焰咆哮虎",
        opponent_actives=["熾焰咆哮虎"],
    )
    storage.save(sess)
    return ToolContext(db=db, meta=meta, team_store=team_store, storage=storage, api_url="http://127.0.0.1:59999")


def test_mcp_server_instantiation_and_tool_dispatch(tmp_path: Path) -> None:
    srv = create_mcp_server(api_url="http://127.0.0.1:59999")
    assert srv.name == "poke-champion-helper"

    schemas = get_openai_tool_schemas()
    tool_names = {s["function"]["name"] for s in schemas}
    assert "get_tactical_context" in tool_names
    assert "calculate_damage_tool" in tool_names
    assert "compare_speeds" in tool_names
    assert "lookup_pokemon" in tool_names

    ctx = _make_sample_ctx(tmp_path)

    tac = dispatch_mcp_tool("get_tactical_context", {"lang": "zh-Hant"}, ctx=ctx)
    assert tac["battle"]["turn"] == 2
    assert tac["battle"]["format"] == "doubles"
    assert len(tac["my_active"]) == 1
    assert tac["my_active"][0]["exact_stats"]["spe"] == 141
    assert len(tac["my_bench"]) == 1

    teams = dispatch_mcp_tool("list_user_teams", {}, ctx=ctx)
    assert teams["active_team_id"] == "test_team_1"
    assert len(teams["teams"]) == 1

    got_team = dispatch_mcp_tool("get_user_team", {}, ctx=ctx)
    assert got_team["name"] == "測試雙打"

    poke = dispatch_mcp_tool("lookup_pokemon", {"query": "Garchomp", "battle_format": "doubles"}, ctx=ctx)
    assert poke["names"]["zh-Hant"] == "烈咬陸鯊"
    assert poke["base_stats"]["spe"] == 102

    mv = dispatch_mcp_tool("lookup_move", {"query": "Rock Slide"}, ctx=ctx)
    assert mv["name"] == "岩崩"
    assert mv["target"] == "all_opponents"

    spd = dispatch_mcp_tool(
        "compare_speeds",
        {"player_pokemon": "烈咬陸鯊", "opponent_pokemon": "熾焰咆哮虎", "player_exact_speed": 141},
        ctx=ctx,
    )
    assert spd["player"]["exact_speed"] == 141

    dmg = dispatch_mcp_tool(
        "calculate_damage_tool",
        {"attacker": "班基拉斯", "defender": "熾焰咆哮虎", "move": "岩崩", "is_doubles_spread": True, "attacker_stat_override": 204},
        ctx=ctx,
    )
    assert dmg["max_dmg"] > 0

    replays = dispatch_mcp_tool("list_battle_replays", {"limit": 5}, ctx=ctx)
    assert len(replays["sessions"]) == 1

    unknown = dispatch_mcp_tool("non_existent_tool", {}, ctx=ctx)
    assert "error" in unknown


def test_openai_mcp_coach_disabled_by_default_and_tool_loop(tmp_path: Path) -> None:
    ctx = _make_sample_ctx(tmp_path)
    cfg_path = tmp_path / "llm.local.yaml"

    # 1. Off by default
    coach = OpenAIMcpCoach(config_path=cfg_path)
    assert coach.config.enabled is False
    disabled_res = coach.advise(ctx, lang="zh-Hant", turn=1, phase="command")
    assert disabled_res.error is not None
    assert "未啟用" in disabled_res.error

    # 2. Multi-round OpenAI tool-calling loop with MockTransport
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            assert "tools" in body
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_tactical_context",
                                            "arguments": json.dumps({"lang": "zh-Hant"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        # Round 2 must include tool message
        assert any(m.get("role") == "tool" and "烈咬陸鯊" in m.get("content", "") for m in body["messages"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "首選：烈咬陸鯊大地之力擊殺熾焰咆哮虎。"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    coach_on = OpenAIMcpCoach(config_path=cfg_path, http_client=client)
    coach_on.save_config(
        {
            "enabled": True,
            "base_url": "http://mock-llm.local/v1",
            "api_key": "sk-secret-key-9999",
            "model": "qwen2.5:14b",
            "log_thoughts_path": str(tmp_path / "loop.log"),
        }
    )
    advice = coach_on.advise(ctx, lang="zh-Hant", turn=2, phase="command")
    assert advice.error is None
    assert "烈咬陸鯊" in advice.text
    assert len(advice.tool_calls_used) == 1
    assert advice.tool_calls_used[0]["tool"] == "get_tactical_context"


def test_openai_mcp_coach_400_toolless_fallback(tmp_path: Path) -> None:
    ctx = _make_sample_ctx(tmp_path)
    cfg_path = tmp_path / "llm_fallback.yaml"
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "tools" in body:
            return httpx.Response(400, json={"error": {"message": "tools parameter unsupported"}})
        assert "當前結構化局面數據(MCP)" in body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "備選策略：守住試探。"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    coach = OpenAIMcpCoach(config_path=cfg_path, http_client=client)
    coach.save_config(
        {
            "enabled": True,
            "base_url": "http://mock-llm.local/v1",
            "model": "local-gguf",
            "log_thoughts_path": str(tmp_path / "fallback.log"),
        }
    )
    advice = coach.advise(ctx, lang="zh-Hant", turn=2, phase="command")
    assert advice.error is None
    assert "守住" in advice.text
    assert advice.tool_calls_used[0]["mode"] == "fallback_embed"


def test_fastapi_teams_llm_and_mcp_endpoints(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "battles.db",
        meta_dir=tmp_path / "meta",
        teams_path=tmp_path / "teams.json",
        llm_config_path=tmp_path / "llm.local.yaml",
    )
    client = TestClient(app)

    # Catalog includes 25 natures
    cat = client.get("/api/catalog").json()
    assert len(cat["natures"]) == 25

    # Import Showdown paste
    paste_resp = client.post(
        "/api/teams/import_paste",
        json={
            "text": "Tyranitar @ Assault Vest\nAbility: Sand Stream\nEVs: 252 HP / 252 Atk / 4 SpD\nAdamant Nature\n- Rock Slide",
            "team_name": "API測試隊",
            "format": "doubles",
            "activate": True,
        },
    )
    assert paste_resp.status_code == 200
    t_id = paste_resp.json()["team"]["team_id"]
    assert paste_resp.json()["active_team_id"] == t_id

    listed = client.get("/api/teams").json()
    assert len(listed["teams"]) == 1

    # LLM config key masking & preservation
    upd = client.post(
        "/api/llm/config",
        json={
            "enabled": True,
            "auto_advise_realtime": False,
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key": "sk-supersecret1234",
            "model": "gpt-4o-mini",
        },
    )
    assert upd.status_code == 200
    body = upd.json()
    assert body["has_api_key"] is True
    assert "supersecret" not in body["api_key"]
    assert "****" in body["api_key"]

    # Updating other fields with blank api_key preserves secret
    upd2 = client.post("/api/llm/config", json={"enabled": True, "api_key": "", "model": "qwen2.5:7b"})
    assert upd2.status_code == 200
    assert upd2.json()["has_api_key"] is True
    assert upd2.json()["model"] == "qwen2.5:7b"

    # MCP info endpoint
    mcp_info = client.get("/api/mcp/info")
    assert mcp_info.status_code == 200
    assert "poke-champion-helper" in mcp_info.json()["claude_desktop_snippet"]["mcpServers"]

    # Delete team
    del_resp = client.delete(f"/api/teams/{t_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] == t_id


def test_llm_prompt_rules_roster_context_length_and_thought_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _make_sample_ctx(tmp_path)
    thought_log = tmp_path / "thoughts.log"
    monkeypatch.setenv("POKE_HELPER_LLM_ENABLED", "true")
    monkeypatch.setenv("POKE_HELPER_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("POKE_HELPER_LLM_MODEL", "qwen3:14b")
    monkeypatch.setenv("POKE_HELPER_LLM_CONTEXT_LENGTH", "1024")
    monkeypatch.setenv("POKE_HELPER_LLM_MAX_TOKENS", "512")
    monkeypatch.setenv("POKE_HELPER_LLM_LOG_PATH", str(thought_log))

    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        assert body["max_tokens"] == 512
        assert body["options"]["num_ctx"] == 1024

        sys_msg = body["messages"][0]["content"]
        usr_msg = body["messages"][1]["content"]
        assert "BATTLE OBJECTIVE" in sys_msg
        assert "TOOL-ROUTING PLAYBOOK" in sys_msg
        assert "floor(floor(22" not in sys_msg
        for tool_name in (
            "get_tactical_context",
            "calculate_damage_tool",
            "compare_speeds",
            "lookup_pokemon",
            "lookup_move",
            "infer_opponent_build",
        ):
            assert tool_name in sys_msg
        assert "ONLY ONE concise, direct tactical sentence" in sys_msg
        assert "我方精靈" in usr_msg and "烈咬陸鯊" in usr_msg and "班基拉斯" in usr_msg
        assert "對手精靈" in usr_msg and "熾焰咆哮虎" in usr_msg

        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "先確認速度與對手可能道具。",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc_lookup",
                                        "type": "function",
                                        "function": {
                                            "name": "lookup_pokemon",
                                            "arguments": json.dumps({"query": "Garchomp"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )

        tool_msg = next(m for m in body["messages"] if m.get("role") == "tool")
        # Context length=1024 caps each serialized tool result to <= ~1536 chars
        assert len(tool_msg["content"]) <= 1600
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "烈咬陸鯊141速快過咆哮虎，大地之力可直接擊倒。",
                            "content": (
                                "<think>計算傷害後確認大地之力確一。</think>\n\n"
                                "**推薦操作**：建議烈咬陸鯊直接使用大地之力擊倒熾焰咆哮虎。\n"
                                "備選方案：若懷疑氣勢披帶可改用守住試探。"
                            ),
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    coach = OpenAIMcpCoach(config_path=tmp_path / "nonexistent.yaml", http_client=client)
    assert coach.config.context_length == 1024
    assert coach.config.max_tokens == 512

    advice = coach.advise(ctx, lang="zh-Hant", turn=2, phase="command", battle_format="doubles")
    assert advice.error is None
    # Public text is strictly stripped of thoughts & condensed to the single sentence
    assert "<think>" not in advice.text
    assert "備選方案" not in advice.text
    assert advice.text == "推薦操作：建議烈咬陸鯊直接使用大地之力擊倒熾焰咆哮虎。"

    # Full thoughts must be persisted in the log file
    log_text = thought_log.read_text(encoding="utf-8")
    assert "先確認速度與對手可能道具。" in log_text
    assert "計算傷害後確認大地之力確一。" in log_text
    assert "烈咬陸鯊141速快過咆哮虎" in log_text
    assert "FinalAdvice: 推薦操作：建議烈咬陸鯊直接使用大地之力擊倒熾焰咆哮虎。" in log_text


def test_mcp_calculate_damage_full_rules_and_live_auto_injection(tmp_path: Path) -> None:
    ctx = _make_sample_ctx(tmp_path)

    # 1. Live auto-injection: attacker=烈咬陸鯊 (Life Orb 1.3x + SpA 143) -> 大地之力 hits 熾焰咆哮虎 (88% HP)
    res_live = dispatch_mcp_tool(
        "calculate_damage_tool",
        {"attacker": "烈咬陸鯊", "defender": "熾焰咆哮虎", "move": "大地之力"},
        ctx=ctx,
    )
    assert res_live["applied_modifiers"]["item_mult"] == 1.3
    assert "殘血 88%" in res_live["ko_at_current_hp"]

    # 2. Weather (Sandstorm boosts Rock SpD 1.5x) & Grassy Terrain (Earthquake 0.5x)
    dmg_normal = dispatch_mcp_tool(
        "calculate_damage_tool",
        {"attacker": "烈咬陸鯊", "defender": "班基拉斯", "move": "大地之力", "use_live_context": False},
        ctx=ctx,
    )
    dmg_sand = dispatch_mcp_tool(
        "calculate_damage_tool",
        {"attacker": "烈咬陸鯊", "defender": "班基拉斯", "move": "大地之力", "weather": "沙暴", "use_live_context": False},
        ctx=ctx,
    )
    assert dmg_sand["max_dmg"] < dmg_normal["min_dmg"]

    dmg_eq_plain = dispatch_mcp_tool(
        "calculate_damage_tool",
        {"attacker": "烈咬陸鯊", "defender": "熾焰咆哮虎", "move": "地震", "use_live_context": False},
        ctx=ctx,
    )
    dmg_eq_grassy = dispatch_mcp_tool(
        "calculate_damage_tool",
        {"attacker": "烈咬陸鯊", "defender": "熾焰咆哮虎", "move": "地震", "terrain": "青草場地", "use_live_context": False},
        ctx=ctx,
    )
    assert dmg_eq_grassy["max_dmg"] < dmg_eq_plain["max_dmg"]

    # 3. Intimidate (-1 Atk) & Burn & Screen vs Crit bypass
    dmg_intimidated = dispatch_mcp_tool(
        "calculate_damage_tool",
        {
            "attacker": "班基拉斯",
            "defender": "熾焰咆哮虎",
            "move": "岩崩",
            "attacker_stage": -1,
            "has_screen": True,
            "is_burned": True,
            "use_live_context": False,
        },
        ctx=ctx,
    )
    dmg_crit_bypass = dispatch_mcp_tool(
        "calculate_damage_tool",
        {
            "attacker": "班基拉斯",
            "defender": "熾焰咆哮虎",
            "move": "岩崩",
            "attacker_stage": -1,
            "has_screen": True,
            "is_burned": True,
            "is_crit": True,
            "use_live_context": False,
        },
        ctx=ctx,
    )
    assert dmg_crit_bypass["min_dmg"] > dmg_intimidated["max_dmg"] * 3

    # 4. compare_speeds auto-injects 烈咬陸鯊 exact speed (141) from live session
    spd_live = dispatch_mcp_tool(
        "compare_speeds",
        {"player_pokemon": "烈咬陸鯊", "opponent_pokemon": "熾焰咆哮虎"},
        ctx=ctx,
    )
    assert spd_live["player"]["exact_speed"] == 141
