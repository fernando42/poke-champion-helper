"""Token-efficient, high-precision Tactical Context Bundler for MCP & LLM Battle Coach."""

from __future__ import annotations

from typing import Any

from poke_helper.assistant.damage_calc import calculate_damage
from poke_helper.assistant.pokedex_data import PokedexDB
from poke_helper.assistant.type_chart import defensive_profile
from poke_helper.state.models import BattleSession, PokemonBattleState
from poke_helper.state.team_store import UserTeam


def _summarize_moves(mon: PokemonBattleState, db: PokedexDB, lang: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for mv in mon.moves:
        m_ent = db.move_by_name.get(mv.name)
        out.append(
            {
                "name": m_ent.label(lang) if m_ent else mv.name,
                "canonical_name": mv.name,
                "type": db.type_label(m_ent.type, lang) if m_ent else None,
                "category": m_ent.category if m_ent else None,
                "power": m_ent.power if m_ent else None,
                "priority": m_ent.priority if m_ent else 0,
                "target": m_ent.target if m_ent else "single",
                "pp_current": mv.pp_current,
                "pp_max": mv.pp_max,
                "pp_used": mv.pp_used,
            }
        )
    return out


def build_tactical_context(
    session: BattleSession,
    advice: dict[str, Any],
    active_team: UserTeam | None,
    db: PokedexDB,
    lang: str = "zh-Hant",
) -> dict[str, Any]:
    """Bundle all verified facts (exact user stats, revealed opponent info, pdetail meta, speed, damage) into JSON."""
    player_active_names = list(session.player_actives) or ([session.player_active] if session.player_active else [])
    opp_active_names = list(session.opponent_actives) or ([session.opponent_active] if session.opponent_active else [])

    # 1. My active Pokémon (with exact stats, item, ability, moves, status)
    my_active: list[dict[str, Any]] = []
    for pname in player_active_names:
        mon = session.player_team.get(pname)
        if not mon:
            continue
        p_ent = db.pokemon_by_name.get(mon.name)
        my_active.append(
            {
                "name": p_ent.label(lang) if p_ent else mon.name,
                "types": [db.type_label(t, lang) for t in p_ent.types] if p_ent else [],
                "is_selecting_command": mon.name == session.selecting_pokemon,
                "hp": f"{mon.hp_current}/{mon.hp_max} ({mon.hp_pct}%)" if mon.hp_current is not None else f"{mon.hp_pct}%",
                "status": mon.status,
                "item": mon.item,
                "ability": mon.ability,
                "nature": mon.nature,
                "exact_stats": mon.exact_stats,
                "moves": _summarize_moves(mon, db, lang),
            }
        )

    # 2. My bench Pokémon (from active battle session + bound UserTeam)
    my_bench: list[dict[str, Any]] = []
    seen_bench: set[str] = set(player_active_names)
    for mon in session.player_team.values():
        if mon.name in seen_bench or mon.is_fainted:
            continue
        seen_bench.add(mon.name)
        p_ent = db.pokemon_by_name.get(mon.name)
        my_bench.append(
            {
                "name": p_ent.label(lang) if p_ent else mon.name,
                "types": [db.type_label(t, lang) for t in p_ent.types] if p_ent else [],
                "hp": f"{mon.hp_current}/{mon.hp_max} ({mon.hp_pct}%)" if mon.hp_current is not None else f"{mon.hp_pct}%",
                "status": mon.status,
                "item": mon.item,
                "ability": mon.ability,
                "nature": mon.nature,
                "exact_stats": mon.exact_stats,
                "moves": [m["name"] for m in _summarize_moves(mon, db, lang)],
                "notes": mon.notes,
            }
        )
    if active_team:
        for member in active_team.members:
            if member.species in seen_bench:
                continue
            seen_bench.add(member.species)
            p_ent = db.pokemon_by_name.get(member.species)
            my_bench.append(
                {
                    "name": p_ent.label(lang) if p_ent else member.species,
                    "types": [db.type_label(t, lang) for t in p_ent.types] if p_ent else [],
                    "hp": "100% (未上場)",
                    "item": member.item,
                    "ability": member.ability,
                    "nature": member.nature,
                    "exact_stats": member.stats.to_plain_dict(),
                    "moves": [db.move_label(mv, lang) for mv in member.moves],
                    "notes": member.notes,
                }
            )

    # 3. Opponent active Pokémon + pdetail unrevealed move/item predictions
    meta_by_name = {m.get("pokemon_name"): m for m in (advice.get("opponent_metas") or [])}
    opp_active: list[dict[str, Any]] = []
    for oname in opp_active_names:
        mon = session.opponent_team.get(oname)
        if not mon:
            continue
        o_ent = db.pokemon_by_name.get(mon.name)
        disp = o_ent.label(lang) if o_ent else mon.name
        m_meta = meta_by_name.get(disp) or {}
        weak = defensive_profile(o_ent.types) if o_ent else {}
        opp_active.append(
            {
                "name": disp,
                "types": [db.type_label(t, lang) for t in o_ent.types] if o_ent else [],
                "weaknesses": {k: [db.type_label(t, lang) for t in v] for k, v in weak.items() if v},
                "hp_pct": mon.hp_pct,
                "status": mon.status,
                "revealed_item": mon.item,
                "revealed_ability": mon.ability,
                "revealed_moves": _summarize_moves(mon, db, lang),
                "pdetail_predicted_unrevealed_moves": [
                    {"name": x["name"], "usage_pct": x["usage_pct"]}
                    for x in (m_meta.get("predicted_unrevealed_moves") or [])[:5]
                ],
                "pdetail_top_items": m_meta.get("top_items", [])[:4],
                "pdetail_top_spreads": [
                    {"label": x["label"], "usage_pct": x["usage_pct"]} for x in (m_meta.get("top_spreads") or [])[:2]
                ],
            }
        )

    # 4. Opponent seen bench
    opp_bench = []
    for mon in session.opponent_team.values():
        if mon.name in opp_active_names:
            continue
        o_ent = db.pokemon_by_name.get(mon.name)
        opp_bench.append(
            {
                "name": o_ent.label(lang) if o_ent else mon.name,
                "fainted": mon.is_fainted,
                "hp_pct": 0.0 if mon.is_fainted else mon.hp_pct,
                "revealed_moves": [db.move_label(m.name, lang) for m in mon.moves],
                "revealed_item": mon.item,
            }
        )

    # 5. Damage matrix for ALL active player Pokémon vs ALL active opponent Pokémon (crucial for Doubles!)
    damage_matrix: list[dict[str, Any]] = []
    for pname in player_active_names:
        pm = session.player_team.get(pname)
        p_ent = db.pokemon_by_name.get(pname) if pm else None
        if not pm or not p_ent:
            continue
        for oname in opp_active_names:
            om = session.opponent_team.get(oname)
            o_ent = db.pokemon_by_name.get(oname) if om else None
            if not om or not o_ent:
                continue
            for mv in pm.moves:
                m_ent = db.move_by_name.get(mv.name)
                if not m_ent or m_ent.power <= 0:
                    continue
                stat_k = "atk" if m_ent.category == "physical" else "spa"
                def_k = "def" if m_ent.category == "physical" else "spd"
                is_spread = session.format == "doubles" and m_ent.target in ("all_opponents", "all_other_pokemon")
                mv_item_mult = 1.3 if pm.item == "生命寶珠" else (
                    1.5 if (pm.item == "講究頭帶" and m_ent.category == "physical") or (pm.item == "講究眼鏡" and m_ent.category == "special") else 1.0
                )
                dmg = calculate_damage(
                    move_name=m_ent.label(lang),
                    move_type=m_ent.type,
                    move_category=m_ent.category,
                    move_power=m_ent.power,
                    attacker_types=p_ent.types,
                    attacker_base_offense=p_ent.base_stats[stat_k],
                    defender_types=o_ent.types,
                    defender_base_hp=o_ent.base_stats["hp"],
                    defender_base_defense=o_ent.base_stats[def_k],
                    attacker_stat_override=pm.exact_stats.get(stat_k),
                    weather=session.field.weather,
                    terrain=session.field.terrain,
                    battle_format=session.format,
                    defender_assault_vest=(om.item == "突擊背心"),
                    defender_current_hp_pct=om.hp_pct,
                    item_mult=mv_item_mult,
                    is_doubles_spread=is_spread,
                    is_burned=(pm.status == "灼傷"),
                )
                entry: dict[str, Any] = {
                    "attacker": p_ent.label(lang),
                    "move": dmg.move_name,
                    "target": o_ent.label(lang),
                    "target_hp_pct": om.hp_pct,
                    "pct_range": f"{dmg.min_pct}%-{dmg.max_pct}%",
                    "effectiveness": dmg.effectiveness,
                    "ko_summary": dmg.ko_summary,
                    "is_spread_0_75x": is_spread,
                }
                if dmg.ko_at_current_hp:
                    entry["ko_at_current_hp"] = dmg.ko_at_current_hp
                damage_matrix.append(entry)

    effective_format = session.format
    if not session.events and not session.opponent_team and active_team and active_team.format in ("singles", "doubles"):
        effective_format = active_team.format
    format_label = (
        "雙打對戰 (Doubles 4v4, 場上 2v2)"
        if effective_format == "doubles"
        else "單打對戰 (Singles 3v3, 場上 1v1)"
    )

    return {
        "lang": lang,
        "battle": {
            "session_id": session.session_id,
            "format": effective_format,
            "format_label": format_label,
            "bring_count": 4 if effective_format == "doubles" else 3,
            "turn": session.turn,
            "phase": session.phase,
            "ended": session.ended_at is not None,
            "selecting_pokemon": db.pokemon_label(session.selecting_pokemon, lang) if session.selecting_pokemon else None,
            "field": session.field.model_dump(),
        },
        "active_team": (
            {"team_id": active_team.team_id, "name": active_team.name, "format": active_team.format}
            if active_team
            else None
        ),
        "team_strategy_notes": active_team.notes if active_team else "",
        "my_active": my_active,
        "my_bench": my_bench,
        "opponent_active": opp_active,
        "opponent_seen_bench": opp_bench,
        "speed_board": advice.get("speed_board", []),
        "speed_proofs": advice.get("speed_proofs", []),
        "damage_matrix": damage_matrix,
        "recent_events": [
            {"turn": ev.turn, "side": ev.side, "detail": ev.detail}
            for ev in session.events[-12:]
        ],
    }
