"""Standard Model Context Protocol (MCP) server & in-process OpenAI tool dispatcher."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

from poke_helper.assistant.advisor import BattleAdvisor
from poke_helper.assistant.battle_mechanics import resolve_mega_evolution, resolve_speed_modifiers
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


_TYPE_BOOST_ITEMS: dict[str, str] = {
    "木炭": "火",
    "神秘水滴": "水",
    "奇跡種子": "草",
    "磁鐵": "電",
    "不融冰": "冰",
    "黑帶": "格鬥",
    "毒針": "毒",
    "柔軟沙子": "地面",
    "銳利鳥嘴": "飛行",
    "彎曲的湯匙": "超能力",
    "銀粉": "蟲",
    "硬石頭": "岩石",
    "詛咒之符": "幽靈",
    "龍之牙": "龍",
    "黑色眼鏡": "惡",
    "金屬膜": "鋼",
    "妖精之羽": "妖精",
    "絲綢圍巾": "一般",
}


def _find_live_pokemon_specs(
    canonical_name: str,
    sess: BattleSession,
    active_team: Any,
    db: PokedexDB,
    prefer_side: str | None = None,
) -> dict[str, Any]:
    """Resolve known item, ability, status, stages, HP%, and exact Lv50 stats (including Mega Stone forms)."""
    out: dict[str, Any] = {
        "exact_stats": {},
        "item": None,
        "ability": None,
        "status": None,
        "hp_pct": None,
        "side": None,
        "stat_stages": {},
        "item_consumed": False,
        "volatile_effects": [],
    }
    sources = (
        [(canonical_name, "player", sess.player_team), (canonical_name, "opponent", sess.opponent_team)]
        if prefer_side != "opponent"
        else [(canonical_name, "opponent", sess.opponent_team), (canonical_name, "player", sess.player_team)]
    )
    for name, side_label, team_map in sources:
        mon = team_map.get(name)
        if mon:
            out["side"] = side_label
            out["exact_stats"] = dict(mon.exact_stats)
            out["item"] = mon.item
            out["ability"] = mon.ability
            out["status"] = mon.status
            out["hp_pct"] = mon.hp_pct
            out["stat_stages"] = dict(mon.stat_stages)
            out["item_consumed"] = mon.item_consumed
            out["volatile_effects"] = list(mon.volatile_effects)
            if mon.hp_max and "hp" not in out["exact_stats"]:
                out["exact_stats"]["hp"] = mon.hp_max
            return out
    if active_team and prefer_side != "opponent":
        for member in active_team.members:
            if member.species == canonical_name:
                out["side"] = "player"
                out["exact_stats"] = member.stats.to_plain_dict()
                out["item"] = member.item
                out["ability"] = member.ability
                return out

    # Support querying Mega form directly (e.g. "超級烈咬陸鯊Z") when base species is in player's team/session
    target_ent = db.pokemon_by_name.get(canonical_name)
    if target_ent and target_ent.form_id > 0 and prefer_side != "opponent":
        for mon in sess.player_team.values():
            b_ent = db.pokemon_by_name.get(mon.name)
            m_info = resolve_mega_evolution(
                b_ent, mon.item, mon.sp_spread, mon.nature, db, fallback_base_stats=mon.exact_stats
            )
            if m_info and m_info["name"] == canonical_name:
                out["side"] = "player"
                out["exact_stats"] = dict(m_info["exact_stats"])
                out["item"] = None
                out["ability"] = mon.ability
                out["status"] = mon.status
                out["hp_pct"] = mon.hp_pct
                out["stat_stages"] = dict(mon.stat_stages)
                out["volatile_effects"] = list(mon.volatile_effects)
                return out
        if active_team:
            for member in active_team.members:
                b_ent = db.pokemon_by_name.get(member.species)
                plain_stats = member.stats.to_plain_dict()
                m_info = resolve_mega_evolution(
                    b_ent,
                    member.item,
                    member.sp_spread.to_plain_dict(),
                    member.nature,
                    db,
                    fallback_base_stats=plain_stats,
                )
                if m_info and m_info["name"] == canonical_name:
                    out["side"] = "player"
                    out["exact_stats"] = dict(m_info["exact_stats"])
                    out["item"] = None
                    out["ability"] = member.ability
                    return out
    return out


def tool_compare_speeds(
    player_pokemon: str,
    opponent_pokemon: str,
    player_exact_speed: int | None = None,
    player_stage: int = 0,
    opponent_stage: int = 0,
    player_tailwind: bool | None = None,
    opponent_tailwind: bool | None = None,
    player_paralyzed: bool | None = None,
    opponent_paralyzed: bool | None = None,
    player_choice_scarf: bool | None = None,
    trick_room: bool | None = None,
    lang: str = "zh-Hant",
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    c = _get_ctx(ctx)
    p_ent, _ = c.db.match_pokemon(player_pokemon, min_score=0.45)
    o_ent, _ = c.db.match_pokemon(opponent_pokemon, min_score=0.45)
    if not p_ent or not o_ent:
        return {"error": f"Unable to match Pokémon: {player_pokemon} vs {opponent_pokemon}"}
    sess, _ = _load_live_session_and_advice(c, lang=lang)
    active_team = c.team_store.get_active_team()
    p_live = _find_live_pokemon_specs(p_ent.zh_hant, sess, active_team, c.db, prefer_side="player")
    o_live = _find_live_pokemon_specs(o_ent.zh_hant, sess, active_team, c.db, prefer_side="opponent")

    exact_spe = player_exact_speed if player_exact_speed is not None else p_live["exact_stats"].get("spe")
    eff_p_stage = player_stage if player_stage != 0 else p_live["stat_stages"].get("spe", 0)
    eff_o_stage = opponent_stage if opponent_stage != 0 else o_live["stat_stages"].get("spe", 0)
    p_tw = player_tailwind if player_tailwind is not None else sess.field.player_tailwind
    o_tw = opponent_tailwind if opponent_tailwind is not None else sess.field.opponent_tailwind
    p_par = player_paralyzed if player_paralyzed is not None else (p_live["status"] == "麻痺")
    o_par = opponent_paralyzed if opponent_paralyzed is not None else (o_live["status"] == "麻痺")
    tr = trick_room if trick_room is not None else sess.field.trick_room

    p_item_for_mod = "講究圍巾" if player_choice_scarf is True else (None if player_choice_scarf is False else p_live["item"])
    p_mod = resolve_speed_modifiers(
        item=p_item_for_mod,
        ability=p_live["ability"],
        status="麻痺" if p_par else p_live["status"],
        weather=sess.field.weather,
        terrain=sess.field.terrain,
        stage=eff_p_stage,
        tailwind=p_tw,
        item_consumed=p_live["item_consumed"],
        volatile_effects=p_live["volatile_effects"],
    )
    o_mod = resolve_speed_modifiers(
        item=o_live["item"],
        ability=o_live["ability"],
        status="麻痺" if o_par else o_live["status"],
        weather=sess.field.weather,
        terrain=sess.field.terrain,
        stage=eff_o_stage,
        tailwind=o_tw,
        item_consumed=o_live["item_consumed"],
        volatile_effects=o_live["volatile_effects"],
    )

    cmp = compare_speed_tiers(
        player_name=p_ent.label(lang),
        player_base_spe=p_ent.base_stats["spe"],
        opp_name=o_ent.label(lang),
        opp_base_spe=o_ent.base_stats["spe"],
        player_stage=eff_p_stage,
        opp_stage=eff_o_stage,
        player_tailwind=p_tw,
        opp_tailwind=o_tw,
        player_paralyzed=p_par,
        opp_paralyzed=o_par,
        trick_room=tr,
        player_exact_speed=exact_spe,
        player_item_speed_mult=p_mod["item_mult"],
        opp_item_speed_mult=o_mod["item_mult"],
        player_ability_speed_mult=p_mod["ability_mult"],
        opp_ability_speed_mult=o_mod["ability_mult"],
        player_ignore_paralysis=p_mod["ignore_paralysis_drop"],
        opp_ignore_paralysis=o_mod["ignore_paralysis_drop"],
        player_modifiers=p_mod["labels"],
        opp_modifiers=o_mod["labels"],
    )
    return cmp.to_dict()


def tool_calculate_damage(
    attacker: str,
    defender: str,
    move: str,
    is_doubles_spread: bool | None = None,
    attacker_stat_override: int | None = None,
    defender_hp_override: int | None = None,
    defender_def_override: int | None = None,
    attacker_sp: int | None = None,
    defender_hp_sp: int | None = None,
    defender_def_sp: int | None = None,
    attacker_ev: int = 252,
    attacker_nature: float = 1.0,
    defender_hp_ev: int = 0,
    defender_def_ev: int = 0,
    attacker_stage: int = 0,
    defender_stage: int = 0,
    weather: str | None = None,
    terrain: str | None = None,
    has_screen: bool | None = None,
    is_burned: bool | None = None,
    item_mult: float | None = None,
    is_crit: bool = False,
    defender_current_hp_pct: float | None = None,
    use_live_context: bool = True,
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

    eff_spread = bool(is_doubles_spread) if is_doubles_spread is not None else False
    eff_weather = weather
    eff_terrain = terrain
    eff_battle_format = "singles"
    eff_atk_stat = attacker_stat_override
    eff_def_hp = defender_hp_override
    eff_def_stat = defender_def_override
    eff_item_mult = item_mult if item_mult is not None else 1.0
    eff_burned = bool(is_burned) if is_burned is not None else False
    eff_has_screen = bool(has_screen) if has_screen is not None else False
    eff_atk_stage = attacker_stage
    eff_def_stage = defender_stage
    eff_cur_pct = defender_current_hp_pct

    atk_item = None
    def_item = None
    atk_ab = None
    def_ab = None
    atk_status = None
    def_status = None
    atk_consumed = False
    def_consumed = False
    atk_vol: list[str] = []
    def_vol: list[str] = []

    if use_live_context:
        sess, _ = _load_live_session_and_advice(c, lang=lang)
        active_team = c.team_store.get_active_team()
        eff_battle_format = sess.format
        if is_doubles_spread is None:
            eff_spread = sess.format == "doubles" and m_ent.target in ("all_opponents", "all_other_pokemon")
        if eff_weather is None:
            eff_weather = sess.field.weather
        if eff_terrain is None:
            eff_terrain = sess.field.terrain

        atk_live = _find_live_pokemon_specs(a_ent.zh_hant, sess, active_team, c.db)
        def_live = _find_live_pokemon_specs(d_ent.zh_hant, sess, active_team, c.db)

        if eff_atk_stat is None and attacker_sp is None:
            eff_atk_stat = atk_live["exact_stats"].get(off_k)
        if eff_def_hp is None and defender_hp_sp is None:
            eff_def_hp = def_live["exact_stats"].get("hp")
        if eff_def_stat is None and defender_def_sp is None:
            eff_def_stat = def_live["exact_stats"].get(def_k)
        if attacker_stage == 0:
            eff_atk_stage = atk_live["stat_stages"].get(off_k, 0)
        if defender_stage == 0:
            eff_def_stage = def_live["stat_stages"].get(def_k, 0)
        if is_burned is None and atk_live["status"] == "灼傷":
            eff_burned = True

        atk_item = None if item_mult is not None else atk_live["item"]
        def_item = def_live["item"]
        atk_ab = atk_live["ability"]
        def_ab = def_live["ability"]
        atk_status = atk_live["status"]
        def_status = def_live["status"]
        atk_consumed = atk_live["item_consumed"]
        def_consumed = def_live["item_consumed"]
        atk_vol = atk_live["volatile_effects"]
        def_vol = def_live["volatile_effects"]

        if has_screen is None:
            if def_live["side"] == "player":
                eff_has_screen = (
                    (sess.field.player_reflect or sess.field.player_aurora_veil)
                    if m_ent.category == "physical"
                    else (sess.field.player_light_screen or sess.field.player_aurora_veil)
                )
            elif def_live["side"] == "opponent":
                eff_has_screen = (
                    (sess.field.opponent_reflect or sess.field.opponent_aurora_veil)
                    if m_ent.category == "physical"
                    else (sess.field.opponent_light_screen or sess.field.opponent_aurora_veil)
                )

        if eff_cur_pct is None and def_live["hp_pct"] is not None and def_live["hp_pct"] < 100.0:
            eff_cur_pct = def_live["hp_pct"]

    res = calculate_damage(
        move_name=m_ent.label(lang),
        canonical_move_name=m_ent.zh_hant,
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
        attacker_stat_override=eff_atk_stat,
        defender_def_override=eff_def_stat,
        defender_hp_override=eff_def_hp,
        attacker_sp=attacker_sp,
        defender_hp_sp=defender_hp_sp,
        defender_def_sp=defender_def_sp,
        attacker_stage=eff_atk_stage,
        defender_stage=eff_def_stage,
        weather=eff_weather,
        terrain=eff_terrain,
        has_screen=eff_has_screen,
        battle_format=eff_battle_format,
        defender_current_hp_pct=eff_cur_pct,
        item_mult=eff_item_mult,
        is_doubles_spread=eff_spread,
        is_crit=is_crit,
        is_burned=eff_burned,
        attacker_item=atk_item,
        defender_item=def_item,
        attacker_ability=atk_ab,
        defender_ability=def_ab,
        attacker_status=atk_status,
        defender_status=def_status,
        attacker_item_consumed=atk_consumed,
        defender_item_consumed=def_consumed,
        attacker_volatiles=atk_vol,
        defender_volatiles=def_vol,
    )
    out = res.to_dict()
    out["attacker"] = a_ent.label(lang)
    out["defender"] = d_ent.label(lang)
    out["is_doubles_spread"] = eff_spread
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
                "description": "Compare Level 50 speed order between two Pokémon (auto-fills your active team's exact speed/Scarf & live Tailwind/Trick Room, plus stat stages & paralysis).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "player_pokemon": {"type": "string"},
                        "opponent_pokemon": {"type": "string"},
                        "player_exact_speed": {"type": "integer"},
                        "player_stage": {"type": "integer", "default": 0},
                        "opponent_stage": {"type": "integer", "default": 0},
                        "player_tailwind": {"type": "boolean"},
                        "opponent_tailwind": {"type": "boolean"},
                        "player_paralyzed": {"type": "boolean"},
                        "opponent_paralyzed": {"type": "boolean"},
                        "player_choice_scarf": {"type": "boolean"},
                        "trick_room": {"type": "boolean"},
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
                "description": "Calculate exact 16-roll Level 50 damage & KO odds (auto-injects live team stats/items, weather, terrain, burn, Assault Vest, current HP%, and Doubles 0.75x spread; supports stat stages & screens).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "attacker": {"type": "string"},
                        "defender": {"type": "string"},
                        "move": {"type": "string"},
                        "is_doubles_spread": {"type": "boolean"},
                        "attacker_stage": {"type": "integer", "default": 0, "description": "Attack/SpA stat stage (-6..+6, e.g. -1 Intimidate, +2 Swords Dance)"},
                        "defender_stage": {"type": "integer", "default": 0, "description": "Defense/SpD stat stage (-6..+6)"},
                        "weather": {"type": "string", "description": "大晴天/下雨/沙暴/下雪 (defaults to live field)"},
                        "terrain": {"type": "string", "description": "電氣場地/青草場地/精神場地/薄霧場地 (defaults to live field)"},
                        "has_screen": {"type": "boolean", "default": False, "description": "Reflect / Light Screen / Aurora Veil active"},
                        "is_burned": {"type": "boolean"},
                        "attacker_stat_override": {"type": "integer"},
                        "defender_hp_override": {"type": "integer"},
                        "defender_def_override": {"type": "integer"},
                        "attacker_sp": {"type": "integer", "description": "Champions 0-32 SP in Attack/SpA"},
                        "defender_hp_sp": {"type": "integer", "description": "Champions 0-32 SP in HP"},
                        "defender_def_sp": {"type": "integer", "description": "Champions 0-32 SP in Def/SpD"},
                        "defender_current_hp_pct": {"type": "number", "description": "Defender current HP% (0-100) for chipped KO verdict"},
                        "item_mult": {"type": "number"},
                        "is_crit": {"type": "boolean", "default": False},
                        "use_live_context": {"type": "boolean", "default": True},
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
            player_stage=int(a.get("player_stage", 0)),
            opponent_stage=int(a.get("opponent_stage", 0)),
            player_tailwind=a.get("player_tailwind"),
            opponent_tailwind=a.get("opponent_tailwind"),
            player_paralyzed=a.get("player_paralyzed"),
            opponent_paralyzed=a.get("opponent_paralyzed"),
            player_choice_scarf=a.get("player_choice_scarf"),
            trick_room=a.get("trick_room"),
            lang=a.get("lang", "zh-Hant"),
            ctx=ctx,
        ),
        "calculate_damage_tool": lambda a: tool_calculate_damage(
            attacker=a["attacker"],
            defender=a["defender"],
            move=a["move"],
            is_doubles_spread=a.get("is_doubles_spread"),
            attacker_stat_override=a.get("attacker_stat_override"),
            defender_hp_override=a.get("defender_hp_override"),
            defender_def_override=a.get("defender_def_override"),
            attacker_sp=a.get("attacker_sp"),
            defender_hp_sp=a.get("defender_hp_sp"),
            defender_def_sp=a.get("defender_def_sp"),
            attacker_stage=int(a.get("attacker_stage", 0)),
            defender_stage=int(a.get("defender_stage", 0)),
            weather=a.get("weather"),
            terrain=a.get("terrain"),
            has_screen=bool(a.get("has_screen", False)),
            is_burned=a.get("is_burned"),
            item_mult=a.get("item_mult"),
            is_crit=bool(a.get("is_crit", False)),
            defender_current_hp_pct=a.get("defender_current_hp_pct"),
            use_live_context=bool(a.get("use_live_context", True)),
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

    @mcp.tool(description="Compare Level 50 speed order between two Pokémon (auto-fills your exact speed/Scarf & live field, plus stat stages & paralysis).")
    def compare_speeds(
        player_pokemon: str,
        opponent_pokemon: str,
        player_exact_speed: int | None = None,
        player_stage: int = 0,
        opponent_stage: int = 0,
        player_tailwind: bool | None = None,
        opponent_tailwind: bool | None = None,
        player_paralyzed: bool | None = None,
        opponent_paralyzed: bool | None = None,
        player_choice_scarf: bool | None = None,
        trick_room: bool | None = None,
        lang: str = "zh-Hant",
    ) -> dict[str, Any]:
        return tool_compare_speeds(
            player_pokemon=player_pokemon,
            opponent_pokemon=opponent_pokemon,
            player_exact_speed=player_exact_speed,
            player_stage=player_stage,
            opponent_stage=opponent_stage,
            player_tailwind=player_tailwind,
            opponent_tailwind=opponent_tailwind,
            player_paralyzed=player_paralyzed,
            opponent_paralyzed=opponent_paralyzed,
            player_choice_scarf=player_choice_scarf,
            trick_room=trick_room,
            lang=lang,
            ctx=ctx,
        )

    @mcp.tool(description="Calculate exact 16-roll Level 50 damage & KO odds (auto-injects live team stats/items, weather, terrain, burn, Assault Vest, current HP%, and Doubles 0.75x spread).")
    def calculate_damage_tool(
        attacker: str,
        defender: str,
        move: str,
        is_doubles_spread: bool | None = None,
        attacker_stat_override: int | None = None,
        defender_hp_override: int | None = None,
        defender_def_override: int | None = None,
        attacker_sp: int | None = None,
        defender_hp_sp: int | None = None,
        defender_def_sp: int | None = None,
        attacker_stage: int = 0,
        defender_stage: int = 0,
        weather: str | None = None,
        terrain: str | None = None,
        has_screen: bool = False,
        is_burned: bool | None = None,
        item_mult: float | None = None,
        is_crit: bool = False,
        defender_current_hp_pct: float | None = None,
        use_live_context: bool = True,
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
            attacker_sp=attacker_sp,
            defender_hp_sp=defender_hp_sp,
            defender_def_sp=defender_def_sp,
            attacker_stage=attacker_stage,
            defender_stage=defender_stage,
            weather=weather,
            terrain=terrain,
            has_screen=has_screen,
            is_burned=is_burned,
            item_mult=item_mult,
            is_crit=is_crit,
            defender_current_hp_pct=defender_current_hp_pct,
            use_live_context=use_live_context,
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
