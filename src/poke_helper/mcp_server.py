"""Standard Model Context Protocol (MCP) server & in-process OpenAI tool dispatcher."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

from poke_helper.assistant.advisor import BattleAdvisor
from poke_helper.assistant.damage_calc import calculate_damage, reverse_infer_offense
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db
from poke_helper.assistant.speed_calc import compare_speed_tiers
from poke_helper.assistant.tactical_context import build_tactical_context
from poke_helper.assistant.type_chart import defensive_profile
from poke_helper.config import get_settings, load_project_env
from poke_helper.state.models import BattleSession
from poke_helper.state.storage import BattleStorage, export_session_markdown
from poke_helper.state.team_store import TeamStore


@dataclass
class ToolContext:
    """Shared context used by both external MCP server calls and in-process AI Coach."""

    db: PokedexDB
    meta: MetaStatsStore
    team_store: TeamStore
    storage: BattleStorage
    api_url: str = "http://127.0.0.1:8765"
    pipeline: Any | None = None  # optional live BattlePipeline when running inside server.py

    @classmethod
    def default(cls, api_url: str | None = None) -> "ToolContext":
        load_project_env()
        settings = get_settings()
        db = get_pokedex_db()
        return cls(
            db=db,
            meta=MetaStatsStore(cache_dir=settings.meta_dir, db=db),
            team_store=TeamStore(path=settings.teams_path, db=db),
            storage=BattleStorage(db_path=settings.db_path),
            api_url=api_url or settings.api_url,
        )


_DEFAULT_CTX: ToolContext | None = None


def _get_ctx(ctx: ToolContext | None = None) -> ToolContext:
    global _DEFAULT_CTX
    if ctx is not None:
        return ctx
    if _DEFAULT_CTX is None:
        _DEFAULT_CTX = ToolContext.default()
    return _DEFAULT_CTX


def _load_live_session_and_advice(ctx: ToolContext, lang: str = "zh-Hant") -> tuple[BattleSession, dict[str, Any]]:
    """Fetch live in-memory battle state from pipeline/API if running, else fallback to latest SQLite session."""
    if ctx.pipeline is not None:
        snap = ctx.pipeline.snapshot()
        sess = BattleSession.model_validate(snap["session"])
        if lang == snap.get("lang"):
            return sess, snap["advice"]
        advisor = BattleAdvisor(db=ctx.db, meta=ctx.meta)
        return sess, advisor.build_advice(sess, lang=lang)

    try:
        resp = httpx.get(f"{ctx.api_url.rstrip('/')}/api/status", timeout=1.5)
        if resp.status_code == 200:
            snap = resp.json()
            sess = BattleSession.model_validate(snap["session"])
            if lang == snap.get("lang"):
                return sess, snap["advice"]
            advisor = BattleAdvisor(db=ctx.db, meta=ctx.meta)
            return sess, advisor.build_advice(sess, lang=lang)
    except Exception:
        pass

    rows = ctx.storage.list_sessions(limit=1)
    sess = ctx.storage.get_session(rows[0]["session_id"]) if rows else None
    if sess is None:
        sess = BattleSession(session_id="empty")
    advisor = BattleAdvisor(db=ctx.db, meta=ctx.meta)
    return sess, advisor.build_advice(sess, lang=lang)


# ---------------------------------------------------------------------------
# Pure deterministic MCP tool implementations
# ---------------------------------------------------------------------------

def tool_get_tactical_context(lang: str = "zh-Hant", ctx: ToolContext | None = None) -> dict[str, Any]:
    c = _get_ctx(ctx)
    sess, advice = _load_live_session_and_advice(c, lang=lang)
    active_team = c.team_store.get_active_team()
    return build_tactical_context(sess, advice, active_team, c.db, lang=lang)


def tool_get_live_battle_state(lang: str = "zh-Hant", ctx: ToolContext | None = None) -> dict[str, Any]:
    c = _get_ctx(ctx)
    sess, advice = _load_live_session_and_advice(c, lang=lang)
    return {"session": sess.model_dump(), "advice": advice}


def tool_list_user_teams(ctx: ToolContext | None = None) -> dict[str, Any]:
    c = _get_ctx(ctx)
    c.team_store.reload()
    return {
        "active_team_id": c.team_store.active_team_id,
        "teams": [
            {
                "team_id": t.team_id,
                "name": t.name,
                "format": t.format,
                "notes": t.notes,
                "members": [m.species for m in t.members],
            }
            for t in c.team_store.list_teams()
        ],
    }


def tool_get_user_team(team_id: str | None = None, ctx: ToolContext | None = None) -> dict[str, Any]:
    c = _get_ctx(ctx)
    c.team_store.reload()
    team = c.team_store.get_team(team_id) if team_id else c.team_store.get_active_team()
    if team is None:
        return {"error": "No matching or active user team found"}
    return team.model_dump(by_alias=True)


def tool_lookup_pokemon(
    query: str,
    battle_format: str = "doubles",
    lang: str = "zh-Hant",
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    c = _get_ctx(ctx)
    p_ent, score = c.db.match_pokemon(query, min_score=0.45)
    if not p_ent:
        return {"error": f"Pokémon not found for query: {query}"}
    weak = defensive_profile(p_ent.types)
    meta = c.meta.get_pokemon_meta(p_ent.dex_id, p_ent.form_id, battle_format=battle_format, lang=lang)
    return {
        "dex_id": p_ent.dex_id,
        "form_id": p_ent.form_id,
        "name": p_ent.label(lang),
        "names": {"zh-Hant": p_ent.zh_hant, "zh-Hans": p_ent.zh_hans, "en": p_ent.en, "ja": p_ent.ja, "ko": p_ent.ko},
        "types": [c.db.type_label(t, lang) for t in p_ent.types],
        "base_stats": p_ent.base_stats,
        "weaknesses": {k: [c.db.type_label(t, lang) for t in v] for k, v in weak.items() if v},
        "season_meta": meta,
        "match_score": round(score, 3),
    }


def tool_lookup_move(query: str, lang: str = "zh-Hant", ctx: ToolContext | None = None) -> dict[str, Any]:
    c = _get_ctx(ctx)
    m_ent, score = c.db.match_move(query, min_score=0.48)
    if not m_ent:
        return {"error": f"Move not found for query: {query}"}
    return {
        "id": m_ent.id,
        "name": m_ent.label(lang),
        "names": {"zh-Hant": m_ent.zh_hant, "zh-Hans": m_ent.zh_hans, "en": m_ent.en, "ja": m_ent.ja, "ko": m_ent.ko},
        "type": c.db.type_label(m_ent.type, lang),
        "category": m_ent.category,
        "power": m_ent.power,
        "pp": m_ent.pp,
        "priority": m_ent.priority,
        "target": m_ent.target,
        "match_score": round(score, 3),
    }


def tool_compare_speeds(
    player_pokemon: str,
    opponent_pokemon: str,
    player_exact_speed: int | None = None,
    player_tailwind: bool = False,
    opponent_tailwind: bool = False,
    trick_room: bool = False,
    lang: str = "zh-Hant",
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    c = _get_ctx(ctx)
    p_ent, _ = c.db.match_pokemon(player_pokemon, min_score=0.45)
    o_ent, _ = c.db.match_pokemon(opponent_pokemon, min_score=0.45)
    if not p_ent or not o_ent:
        return {"error": f"Unable to match Pokémon: {player_pokemon} vs {opponent_pokemon}"}
    cmp = compare_speed_tiers(
        player_name=p_ent.label(lang),
        player_base_spe=p_ent.base_stats["spe"],
        opp_name=o_ent.label(lang),
        opp_base_spe=o_ent.base_stats["spe"],
        player_tailwind=player_tailwind,
        opp_tailwind=opponent_tailwind,
        trick_room=trick_room,
        player_exact_speed=player_exact_speed,
    )
    return cmp.to_dict()


def tool_calculate_damage(
    attacker: str,
    defender: str,
    move: str,
    is_doubles_spread: bool = False,
    attacker_stat_override: int | None = None,
    defender_hp_override: int | None = None,
    defender_def_override: int | None = None,
    attacker_ev: int = 252,
    attacker_nature: float = 1.0,
    defender_hp_ev: int = 0,
    defender_def_ev: int = 0,
    item_mult: float = 1.0,
    is_crit: bool = False,
    lang: str = "zh-Hant",
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    c = _get_ctx(ctx)
    a_ent, _ = c.db.match_pokemon(attacker, min_score=0.45)
    d_ent, _ = c.db.match_pokemon(defender, min_score=0.45)
    m_ent, _ = c.db.match_move(move, min_score=0.48)
    if not a_ent or not d_ent or not m_ent:
        return {"error": "Unable to match attacker, defender, or move"}
    off_k = "atk" if m_ent.category == "physical" else "spa"
    def_k = "def" if m_ent.category == "physical" else "spd"
    res = calculate_damage(
        move_name=m_ent.label(lang),
        move_type=m_ent.type,
        move_category=m_ent.category,
        move_power=m_ent.power,
        attacker_types=a_ent.types,
        attacker_base_offense=a_ent.base_stats[off_k],
        defender_types=d_ent.types,
        defender_base_hp=d_ent.base_stats["hp"],
        defender_base_defense=d_ent.base_stats[def_k],
        attacker_ev=attacker_ev,
        attacker_nature=attacker_nature,
        defender_hp_ev=defender_hp_ev,
        defender_def_ev=defender_def_ev,
        attacker_stat_override=attacker_stat_override,
        defender_def_override=defender_def_override,
        defender_hp_override=defender_hp_override,
        item_mult=item_mult,
        is_doubles_spread=is_doubles_spread,
        is_crit=is_crit,
    )
    out = res.to_dict()
    out["attacker"] = a_ent.label(lang)
    out["defender"] = d_ent.label(lang)
    out["is_doubles_spread"] = is_doubles_spread
    return out


def tool_infer_opponent_build(
    attacker: str,
    defender: str,
    move: str,
    observed_damage: int,
    defender_hp_override: int | None = None,
    defender_def_override: int | None = None,
    is_doubles_spread: bool = False,
    is_crit: bool = False,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    c = _get_ctx(ctx)
    a_ent, _ = c.db.match_pokemon(attacker, min_score=0.45)
    d_ent, _ = c.db.match_pokemon(defender, min_score=0.45)
    m_ent, _ = c.db.match_move(move, min_score=0.48)
    if not a_ent or not d_ent or not m_ent:
        return {"error": "Unable to match attacker, defender, or move"}
    off_k = "atk" if m_ent.category == "physical" else "spa"
    def_k = "def" if m_ent.category == "physical" else "spd"
    matches = reverse_infer_offense(
        observed_damage=observed_damage,
        move_name=m_ent.zh_hant,
        move_type=m_ent.type,
        move_category=m_ent.category,
        move_power=m_ent.power,
        attacker_types=a_ent.types,
        attacker_base_offense=a_ent.base_stats[off_k],
        defender_types=d_ent.types,
        defender_base_hp=d_ent.base_stats["hp"],
        defender_base_defense=d_ent.base_stats[def_k],
        defender_hp_override=defender_hp_override,
        defender_def_override=defender_def_override,
        is_doubles_spread=is_doubles_spread,
        is_crit=is_crit,
    )
    return {"observed_damage": observed_damage, "matching_presets": matches}


def tool_list_battle_replays(limit: int = 10, ctx: ToolContext | None = None) -> list[dict[str, Any]]:
    c = _get_ctx(ctx)
    return c.storage.list_sessions(limit=limit)


def tool_get_battle_replay(session_id: str, ctx: ToolContext | None = None) -> dict[str, Any]:
    c = _get_ctx(ctx)
    sess = c.storage.get_session(session_id)
    if sess is None:
        return {"error": f"Replay session not found: {session_id}"}
    return {"session": sess.model_dump(), "markdown": export_session_markdown(sess)}


# ---------------------------------------------------------------------------
# OpenAI tool-calling schema + in-process dispatcher (shared with OpenAIMcpCoach)
# ---------------------------------------------------------------------------

def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI-compatible function tool definitions backed by our MCP tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_tactical_context",
                "description": "Get the full structured snapshot of the current Pokémon Champions battle (turn, format, field, my exact team stats/moves/bench, opponent revealed info + pdetail predictions, speed board, and pre-computed damage matrix). ALWAYS call this first before giving turn or team-preview advice.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lang": {"type": "string", "enum": ["zh-Hant", "zh-Hans", "en", "ja", "ko"], "default": "zh-Hant"}
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "lookup_pokemon",
                "description": "Look up a Pokémon's official 5-language names, types, base stats, defensive weaknesses, and Season M-9 pdetail usage stats (moves, items, abilities, natures, spreads).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Pokémon name in any supported language"},
                        "battle_format": {"type": "string", "enum": ["singles", "doubles"], "default": "doubles"},
                        "lang": {"type": "string", "default": "zh-Hant"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "lookup_move",
                "description": "Look up a move's type, category (physical/special/status), power, PP, priority, and target (single vs spread AOE).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Move name in any supported language"},
                        "lang": {"type": "string", "default": "zh-Hant"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_speeds",
                "description": "Compare Level 50 speed benchmarks between a player Pokémon and an opponent Pokémon, accounting for exact speed, Tailwind, and Trick Room.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "player_pokemon": {"type": "string"},
                        "opponent_pokemon": {"type": "string"},
                        "player_exact_speed": {"type": "integer"},
                        "player_tailwind": {"type": "boolean", "default": False},
                        "opponent_tailwind": {"type": "boolean", "default": False},
                        "trick_room": {"type": "boolean", "default": False},
                        "lang": {"type": "string", "default": "zh-Hant"},
                    },
                    "required": ["player_pokemon", "opponent_pokemon"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_damage_tool",
                "description": "Calculate exact 16-roll Level 50 damage range and KO verdict (supports exact stat overrides and Doubles 0.75x spread damage).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "attacker": {"type": "string"},
                        "defender": {"type": "string"},
                        "move": {"type": "string"},
                        "is_doubles_spread": {"type": "boolean", "default": False},
                        "attacker_stat_override": {"type": "integer"},
                        "defender_hp_override": {"type": "integer"},
                        "defender_def_override": {"type": "integer"},
                        "item_mult": {"type": "number", "default": 1.0},
                        "is_crit": {"type": "boolean", "default": False},
                        "lang": {"type": "string", "default": "zh-Hant"},
                    },
                    "required": ["attacker", "defender", "move"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "infer_opponent_build",
                "description": "Reverse-infer an opponent's offensive investment/item preset from observed HP damage.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "attacker": {"type": "string"},
                        "defender": {"type": "string"},
                        "move": {"type": "string"},
                        "observed_damage": {"type": "integer"},
                        "defender_hp_override": {"type": "integer"},
                        "is_doubles_spread": {"type": "boolean", "default": False},
                        "is_crit": {"type": "boolean", "default": False},
                    },
                    "required": ["attacker", "defender", "move", "observed_damage"],
                },
            },
        },
    ]


def dispatch_mcp_tool(name: str, arguments: dict[str, Any], ctx: ToolContext | None = None) -> dict[str, Any]:
    """Dispatch a named MCP tool call directly in-process."""
    handlers = {
        "get_tactical_context": lambda a: tool_get_tactical_context(lang=a.get("lang", "zh-Hant"), ctx=ctx),
        "get_live_battle_state": lambda a: tool_get_live_battle_state(lang=a.get("lang", "zh-Hant"), ctx=ctx),
        "list_user_teams": lambda _a: tool_list_user_teams(ctx=ctx),
        "get_user_team": lambda a: tool_get_user_team(team_id=a.get("team_id"), ctx=ctx),
        "lookup_pokemon": lambda a: tool_lookup_pokemon(
            query=a["query"],
            battle_format=a.get("battle_format", "doubles"),
            lang=a.get("lang", "zh-Hant"),
            ctx=ctx,
        ),
        "lookup_move": lambda a: tool_lookup_move(query=a["query"], lang=a.get("lang", "zh-Hant"), ctx=ctx),
        "compare_speeds": lambda a: tool_compare_speeds(
            player_pokemon=a["player_pokemon"],
            opponent_pokemon=a["opponent_pokemon"],
            player_exact_speed=a.get("player_exact_speed"),
            player_tailwind=bool(a.get("player_tailwind", False)),
            opponent_tailwind=bool(a.get("opponent_tailwind", False)),
            trick_room=bool(a.get("trick_room", False)),
            lang=a.get("lang", "zh-Hant"),
            ctx=ctx,
        ),
        "calculate_damage_tool": lambda a: tool_calculate_damage(
            attacker=a["attacker"],
            defender=a["defender"],
            move=a["move"],
            is_doubles_spread=bool(a.get("is_doubles_spread", False)),
            attacker_stat_override=a.get("attacker_stat_override"),
            defender_hp_override=a.get("defender_hp_override"),
            defender_def_override=a.get("defender_def_override"),
            item_mult=float(a.get("item_mult", 1.0)),
            is_crit=bool(a.get("is_crit", False)),
            lang=a.get("lang", "zh-Hant"),
            ctx=ctx,
        ),
        "infer_opponent_build": lambda a: tool_infer_opponent_build(
            attacker=a["attacker"],
            defender=a["defender"],
            move=a["move"],
            observed_damage=int(a["observed_damage"]),
            defender_hp_override=a.get("defender_hp_override"),
            is_doubles_spread=bool(a.get("is_doubles_spread", False)),
            is_crit=bool(a.get("is_crit", False)),
            ctx=ctx,
        ),
        "list_battle_replays": lambda a: {"sessions": tool_list_battle_replays(limit=int(a.get("limit", 10)), ctx=ctx)},
        "get_battle_replay": lambda a: tool_get_battle_replay(session_id=a["session_id"], ctx=ctx),
    }
    fn = handlers.get(name)
    if fn is None:
        return {"error": f"Unknown MCP tool: {name}"}
    return fn(arguments or {})


# ---------------------------------------------------------------------------
# Standard MCPServer instance (mcp 2.x)
# ---------------------------------------------------------------------------

def create_mcp_server(api_url: str | None = None, host: str = "127.0.0.1", port: int = 8766) -> MCPServer:
    ctx = ToolContext.default(api_url=api_url)
    mcp = MCPServer("poke-champion-helper")

    @mcp.tool(description="Get full structured snapshot of the current Pokémon Champions battle, user exact stats, opponent pdetail predictions, speed board, and damage matrix.")
    def get_tactical_context(lang: str = "zh-Hant") -> dict[str, Any]:
        return tool_get_tactical_context(lang=lang, ctx=ctx)

    @mcp.tool(description="Get the raw live BattleSession and BattleAdvisor payload.")
    def get_live_battle_state(lang: str = "zh-Hant") -> dict[str, Any]:
        return tool_get_live_battle_state(lang=lang, ctx=ctx)

    @mcp.tool(description="List all saved user teams and see which team is currently active.")
    def list_user_teams() -> dict[str, Any]:
        return tool_list_user_teams(ctx=ctx)

    @mcp.tool(description="Get full 6-Pokémon build details (stats, SP, nature, ability, item, 4 moves) for a user team.")
    def get_user_team(team_id: str | None = None) -> dict[str, Any]:
        return tool_get_user_team(team_id=team_id, ctx=ctx)

    @mcp.tool(description="Look up a Pokémon's 5-language official names, types, base stats, weaknesses, and Season pdetail usage rates.")
    def lookup_pokemon(query: str, battle_format: str = "doubles", lang: str = "zh-Hant") -> dict[str, Any]:
        return tool_lookup_pokemon(query=query, battle_format=battle_format, lang=lang, ctx=ctx)

    @mcp.tool(description="Look up a move's type, category, power, PP, priority, and target scope.")
    def lookup_move(query: str, lang: str = "zh-Hant") -> dict[str, Any]:
        return tool_lookup_move(query=query, lang=lang, ctx=ctx)

    @mcp.tool(description="Compare Level 50 speed tiers between two Pokémon with optional exact speed, Tailwind, and Trick Room.")
    def compare_speeds(
        player_pokemon: str,
        opponent_pokemon: str,
        player_exact_speed: int | None = None,
        player_tailwind: bool = False,
        opponent_tailwind: bool = False,
        trick_room: bool = False,
        lang: str = "zh-Hant",
    ) -> dict[str, Any]:
        return tool_compare_speeds(
            player_pokemon=player_pokemon,
            opponent_pokemon=opponent_pokemon,
            player_exact_speed=player_exact_speed,
            player_tailwind=player_tailwind,
            opponent_tailwind=opponent_tailwind,
            trick_room=trick_room,
            lang=lang,
            ctx=ctx,
        )

    @mcp.tool(description="Calculate exact 16-roll Level 50 damage range and KO odds (supports exact stats & Doubles 0.75x spread).")
    def calculate_damage_tool(
        attacker: str,
        defender: str,
        move: str,
        is_doubles_spread: bool = False,
        attacker_stat_override: int | None = None,
        defender_hp_override: int | None = None,
        defender_def_override: int | None = None,
        item_mult: float = 1.0,
        is_crit: bool = False,
        lang: str = "zh-Hant",
    ) -> dict[str, Any]:
        return tool_calculate_damage(
            attacker=attacker,
            defender=defender,
            move=move,
            is_doubles_spread=is_doubles_spread,
            attacker_stat_override=attacker_stat_override,
            defender_hp_override=defender_hp_override,
            defender_def_override=defender_def_override,
            item_mult=item_mult,
            is_crit=is_crit,
            lang=lang,
            ctx=ctx,
        )

    @mcp.tool(description="Reverse-infer an opponent's offensive investment/item preset from observed HP damage.")
    def infer_opponent_build(
        attacker: str,
        defender: str,
        move: str,
        observed_damage: int,
        defender_hp_override: int | None = None,
        is_doubles_spread: bool = False,
        is_crit: bool = False,
    ) -> dict[str, Any]:
        return tool_infer_opponent_build(
            attacker=attacker,
            defender=defender,
            move=move,
            observed_damage=observed_damage,
            defender_hp_override=defender_hp_override,
            is_doubles_spread=is_doubles_spread,
            is_crit=is_crit,
            ctx=ctx,
        )

    @mcp.tool(description="List saved battle replays from local SQLite history.")
    def list_battle_replays(limit: int = 10) -> list[dict[str, Any]]:
        return tool_list_battle_replays(limit=limit, ctx=ctx)

    @mcp.tool(description="Get full turn-by-turn Markdown & JSON details of a saved battle replay.")
    def get_battle_replay(session_id: str) -> dict[str, Any]:
        return tool_get_battle_replay(session_id=session_id, ctx=ctx)

    @mcp.prompt(description="Analyze the current turn and recommend optimal moves/targets/switches.")
    def turn_action_advisor(lang: str = "zh-Hant") -> str:
        return (
            f"Call `get_tactical_context(lang={lang!r})` first. Use ONLY verified stats, speed_board, damage_matrix, "
            "and pdetail predictions (use `calculate_damage_tool` or `compare_speeds` for bench switch-ins). "
            "Respond concisely with: 1) Primary & alternative turn play (specify move + target for both slots in Doubles), "
            "2) Opponent threats & likely unrevealed moves/items, 3) Defensive switch/Protect plan."
        )

    @mcp.prompt(description="Recommend 3 (Singles) or 4 (Doubles) lead + back Pokémon during Team Preview.")
    def team_preview_advisor(opponent_species_csv: str, lang: str = "zh-Hant") -> str:
        return (
            f"Call `get_user_team()` and `lookup_pokemon` for each opponent in [{opponent_species_csv}] "
            f"(lang={lang!r}). Recommend the optimal lead(s) and back Pokémon with matchup reasoning."
        )

    @mcp.prompt(description="Coach a post-match review from a saved battle replay.")
    def post_match_coach(session_id: str) -> str:
        return (
            f"Call `get_battle_replay(session_id={session_id!r})` and review key turning points, "
            "misplays/optimizations, and opponent build inferences."
        )

    return mcp
