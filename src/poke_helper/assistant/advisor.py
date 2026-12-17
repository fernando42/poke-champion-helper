"""High-level battle advisor combining live BattleSession, Pokédex, TypeChart, Speed, Damage, and pdetail Meta."""

from __future__ import annotations

from typing import Any

from poke_helper.assistant.battle_mechanics import resolve_mega_evolution, resolve_speed_modifiers
from poke_helper.assistant.damage_calc import calculate_damage
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db
from poke_helper.assistant.speed_calc import compare_speed_tiers, compute_speed_benchmarks
from poke_helper.assistant.type_chart import defensive_profile
from poke_helper.state.models import BattleSession


class BattleAdvisor:
    """Generates real-time competitive insight cards for both Singles (1v1) and Doubles (2v2)."""

    def __init__(self, db: PokedexDB | None = None, meta: MetaStatsStore | None = None) -> None:
        self.db = db or get_pokedex_db()
        self.meta = meta or MetaStatsStore(db=self.db)

    def build_advice(self, session: BattleSession, lang: str = "zh-Hant") -> dict[str, Any]:
        player_active_names = list(session.player_actives) or ([session.player_active] if session.player_active else [])
        opp_active_names = list(session.opponent_actives) or ([session.opponent_active] if session.opponent_active else [])

        player_mons = [session.player_team[n] for n in player_active_names if n in session.player_team]
        opp_mons = [session.opponent_team[n] for n in opp_active_names if n in session.opponent_team]

        player_mon = session.player_team.get(session.player_active) if session.player_active else (player_mons[0] if player_mons else None)
        opp_mon = session.opponent_team.get(session.opponent_active) if session.opponent_active else (opp_mons[0] if opp_mons else None)

        player_entry = self.db.pokemon_by_name.get(player_mon.name) if player_mon else None
        opp_entry = self.db.pokemon_by_name.get(opp_mon.name) if opp_mon else None

        def _localize_weakness(w: dict[str, list[str]] | None) -> dict[str, list[str]] | None:
            if not w:
                return None
            return {k: [self.db.type_label(t, lang) for t in v] for k, v in w.items()}

        # Unified speed board (all active Pokémon + Mega previews sorted fastest -> slowest, reversed in Trick Room)
        speed_board: list[dict[str, Any]] = []
        player_mega_cache: dict[str, dict[str, Any]] = {}
        for side, mons in (("player", player_mons), ("opponent", opp_mons)):
            tw = session.field.player_tailwind if side == "player" else session.field.opponent_tailwind
            for m in mons:
                ent = self.db.pokemon_by_name.get(m.name)
                if not ent:
                    continue
                exact_spe = m.exact_stats.get("spe")
                spe_stage = m.stat_stages.get("spe", 0)
                spd_mod = resolve_speed_modifiers(
                    item=m.item,
                    ability=m.ability,
                    status=m.status,
                    weather=session.field.weather,
                    terrain=session.field.terrain,
                    stage=spe_stage,
                    tailwind=tw,
                    item_consumed=m.item_consumed,
                    volatile_effects=m.volatile_effects,
                )
                bench = compute_speed_benchmarks(
                    name=ent.label(lang),
                    base_speed=ent.base_stats["spe"],
                    stage=spe_stage,
                    tailwind=tw,
                    paralyzed=spd_mod["paralyzed"],
                    exact_speed=exact_spe,
                    item_speed_mult=spd_mod["item_mult"],
                    ability_speed_mult=spd_mod["ability_mult"],
                    ignore_paralysis_drop=spd_mod["ignore_paralysis_drop"],
                    active_modifiers=spd_mod["labels"],
                ).to_dict()
                bench["side"] = side
                bench["hp_pct"] = m.hp_pct
                speed_board.append(bench)

                if side == "player" and not m.is_mega:
                    mega_info = resolve_mega_evolution(
                        base_entry=ent,
                        item_name=m.item,
                        sp_spread=m.sp_spread,
                        nature_name=m.nature,
                        db=self.db,
                        fallback_base_stats=m.exact_stats,
                        lang=lang,
                    )
                    if mega_info is not None:
                        player_mega_cache[m.name] = mega_info
                        m_ent = mega_info["entry"]
                        m_spe = mega_info["exact_stats"].get("spe")
                        m_mod = resolve_speed_modifiers(
                            item=None,
                            ability=m.ability,
                            status=m.status,
                            weather=session.field.weather,
                            terrain=session.field.terrain,
                            stage=spe_stage,
                            tailwind=tw,
                            item_consumed=False,
                            volatile_effects=m.volatile_effects,
                        )
                        m_bench = compute_speed_benchmarks(
                            name=f"⚡ {m_ent.label(lang)}",
                            base_speed=m_ent.base_stats["spe"],
                            stage=spe_stage,
                            tailwind=tw,
                            paralyzed=m_mod["paralyzed"],
                            exact_speed=m_spe,
                            item_speed_mult=m_mod["item_mult"],
                            ability_speed_mult=m_mod["ability_mult"],
                            ignore_paralysis_drop=m_mod["ignore_paralysis_drop"],
                            active_modifiers=["Mega 預估"] + m_mod["labels"],
                            is_mega_preview=True,
                        ).to_dict()
                        m_bench["side"] = side
                        m_bench["hp_pct"] = m.hp_pct
                        speed_board.append(m_bench)

        speed_board.sort(
            key=lambda r: (r["exact_speed"] if r.get("exact_speed") is not None else r["max_positive"]),
            reverse=not session.field.trick_room,
        )

        # Multi-opponent meta cards & defensive weaknesses (1 in Singles, up to 2 in Doubles)
        opponent_metas: list[dict[str, Any]] = []
        opponent_weaknesses_list: list[dict[str, Any]] = []
        for om in opp_mons:
            o_ent = self.db.pokemon_by_name.get(om.name)
            disp_name = o_ent.label(lang) if o_ent else om.name
            if o_ent:
                opponent_weaknesses_list.append(
                    {
                        "name": disp_name,
                        "types": [self.db.type_label(t, lang) for t in o_ent.types],
                        "weaknesses": _localize_weakness(defensive_profile(o_ent.types)),
                    }
                )
            revealed = [m.name for m in om.moves]
            dex_id = om.dex_id or (o_ent.dex_id if o_ent else None)
            form_id = om.form_id if om.dex_id else (o_ent.form_id if o_ent else 0)
            m_data = self.meta.get_pokemon_meta(
                dex_id, form_id, revealed_moves=revealed, battle_format=session.format, lang=lang
            )
            if m_data:
                m_data["pokemon_name"] = disp_name
                opponent_metas.append(m_data)

        advice: dict[str, Any] = {
            "format": session.format,
            "lang": lang,
            "phase": session.phase,
            "selecting_pokemon": self.db.pokemon_label(session.selecting_pokemon, lang) if session.selecting_pokemon else None,
            "field": session.field.model_dump(),
            "speed_proofs": [sp.model_dump() for sp in session.speed_proofs[-6:]],
            "player_active": player_mon.model_dump() if player_mon else None,
            "opponent_active": opp_mon.model_dump() if opp_mon else None,
            "player_types": [self.db.type_label(t, lang) for t in player_entry.types] if player_entry else [],
            "opponent_types": [self.db.type_label(t, lang) for t in opp_entry.types] if opp_entry else [],
            "opponent_weaknesses": _localize_weakness(defensive_profile(opp_entry.types)) if opp_entry else None,
            "opponent_weaknesses_list": opponent_weaknesses_list,
            "player_weaknesses": _localize_weakness(defensive_profile(player_entry.types)) if player_entry else None,
            "speed_comparison": None,
            "speed_board": speed_board,
            "damage_estimates": [],
            "opponent_meta": opponent_metas[0] if opponent_metas else None,
            "opponent_metas": opponent_metas,
            "meta_loaded_count": self.meta.entry_count,
            "meta_format_counts": self.meta.format_counts(),
        }

        if player_entry and opp_entry and player_mon and opp_mon:
            p_stage = player_mon.stat_stages.get("spe", 0)
            o_stage = opp_mon.stat_stages.get("spe", 0)
            p_mod = resolve_speed_modifiers(
                item=player_mon.item,
                ability=player_mon.ability,
                status=player_mon.status,
                weather=session.field.weather,
                terrain=session.field.terrain,
                stage=p_stage,
                tailwind=session.field.player_tailwind,
                item_consumed=player_mon.item_consumed,
                volatile_effects=player_mon.volatile_effects,
            )
            o_mod = resolve_speed_modifiers(
                item=opp_mon.item,
                ability=opp_mon.ability,
                status=opp_mon.status,
                weather=session.field.weather,
                terrain=session.field.terrain,
                stage=o_stage,
                tailwind=session.field.opponent_tailwind,
                item_consumed=opp_mon.item_consumed,
                volatile_effects=opp_mon.volatile_effects,
            )
            speed = compare_speed_tiers(
                player_name=player_entry.label(lang),
                player_base_spe=player_entry.base_stats["spe"],
                opp_name=opp_entry.label(lang),
                opp_base_spe=opp_entry.base_stats["spe"],
                player_stage=p_stage,
                opp_stage=o_stage,
                player_tailwind=session.field.player_tailwind,
                opp_tailwind=session.field.opponent_tailwind,
                player_paralyzed=p_mod["paralyzed"],
                opp_paralyzed=o_mod["paralyzed"],
                trick_room=session.field.trick_room,
                player_exact_speed=player_mon.exact_stats.get("spe"),
                player_item_speed_mult=p_mod["item_mult"],
                opp_item_speed_mult=o_mod["item_mult"],
                player_ability_speed_mult=p_mod["ability_mult"],
                opp_ability_speed_mult=o_mod["ability_mult"],
                player_ignore_paralysis=p_mod["ignore_paralysis_drop"],
                opp_ignore_paralysis=o_mod["ignore_paralysis_drop"],
                player_modifiers=p_mod["labels"],
                opp_modifiers=o_mod["labels"],
            )
            mega_info = player_mega_cache.get(player_mon.name)
            if mega_info is not None:
                m_ent = mega_info["entry"]
                m_spe = mega_info["exact_stats"].get("spe")
                m_mod = resolve_speed_modifiers(
                    item=None,
                    ability=player_mon.ability,
                    status=player_mon.status,
                    weather=session.field.weather,
                    terrain=session.field.terrain,
                    stage=p_stage,
                    tailwind=session.field.player_tailwind,
                    volatile_effects=player_mon.volatile_effects,
                )
                mega_cmp = compare_speed_tiers(
                    player_name=m_ent.label(lang),
                    player_base_spe=m_ent.base_stats["spe"],
                    opp_name=opp_entry.label(lang),
                    opp_base_spe=opp_entry.base_stats["spe"],
                    player_stage=p_stage,
                    opp_stage=o_stage,
                    player_tailwind=session.field.player_tailwind,
                    opp_tailwind=session.field.opponent_tailwind,
                    player_paralyzed=m_mod["paralyzed"],
                    opp_paralyzed=o_mod["paralyzed"],
                    trick_room=session.field.trick_room,
                    player_exact_speed=m_spe,
                    player_item_speed_mult=m_mod["item_mult"],
                    opp_item_speed_mult=o_mod["item_mult"],
                    player_ability_speed_mult=m_mod["ability_mult"],
                    opp_ability_speed_mult=o_mod["ability_mult"],
                    player_ignore_paralysis=m_mod["ignore_paralysis_drop"],
                    opp_ignore_paralysis=o_mod["ignore_paralysis_drop"],
                )
                speed.verdict = f"{speed.verdict} ｜ ⚡ Mega後({m_ent.label(lang)}): {mega_cmp.verdict}"
            advice["speed_comparison"] = speed.to_dict()

        # Quick damage estimates for command-selecting player Pokémon against ALL active opponents (1 or 2)
        if player_mon and player_entry and opp_mons:
            mega_info = player_mega_cache.get(player_mon.name)
            for om in opp_mons:
                o_ent = self.db.pokemon_by_name.get(om.name)
                if not o_ent:
                    continue
                for mv in player_mon.moves:
                    m_entry = self.db.move_by_name.get(mv.name)
                    if not m_entry or m_entry.power <= 0:
                        continue
                    stat_key = "atk" if m_entry.category == "physical" else "spa"
                    def_key = "def" if m_entry.category == "physical" else "spd"
                    off_base = player_entry.base_stats[stat_key]
                    off_override = player_mon.exact_stats.get(stat_key)
                    def_base = o_ent.base_stats[def_key]
                    has_screen = (
                        (session.field.opponent_reflect or session.field.opponent_aurora_veil)
                        if m_entry.category == "physical"
                        else (session.field.opponent_light_screen or session.field.opponent_aurora_veil)
                    )
                    is_spread = session.format == "doubles" and m_entry.target in ("all_opponents", "all_other_pokemon")
                    dmg = calculate_damage(
                        move_name=m_entry.label(lang),
                        canonical_move_name=m_entry.zh_hant,
                        move_type=m_entry.type,
                        move_category=m_entry.category,
                        move_power=m_entry.power,
                        attacker_types=player_entry.types,
                        attacker_base_offense=off_base,
                        defender_types=o_ent.types,
                        defender_base_hp=o_ent.base_stats["hp"],
                        defender_base_defense=def_base,
                        attacker_stat_override=off_override,
                        defender_def_override=om.exact_stats.get(def_key) if om.exact_stats else None,
                        defender_hp_override=om.hp_max,
                        attacker_stage=player_mon.stat_stages.get(stat_key, 0),
                        defender_stage=om.stat_stages.get(def_key, 0),
                        weather=session.field.weather,
                        terrain=session.field.terrain,
                        has_screen=has_screen,
                        battle_format=session.format,
                        defender_current_hp_pct=om.hp_pct,
                        is_doubles_spread=is_spread,
                        attacker_item=player_mon.item,
                        defender_item=om.item,
                        attacker_ability=player_mon.ability,
                        defender_ability=om.ability,
                        attacker_status=player_mon.status,
                        defender_status=om.status,
                        attacker_item_consumed=player_mon.item_consumed,
                        defender_item_consumed=om.item_consumed,
                        attacker_volatiles=player_mon.volatile_effects,
                        defender_volatiles=om.volatile_effects,
                    ).to_dict()
                    dmg["target_name"] = o_ent.label(lang)
                    dmg["is_spread"] = is_spread

                    if mega_info is not None:
                        m_ent = mega_info["entry"]
                        m_off_override = mega_info["exact_stats"].get(stat_key)
                        m_dmg = calculate_damage(
                            move_name=m_entry.label(lang),
                            canonical_move_name=m_entry.zh_hant,
                            move_type=m_entry.type,
                            move_category=m_entry.category,
                            move_power=m_entry.power,
                            attacker_types=m_ent.types,
                            attacker_base_offense=m_ent.base_stats[stat_key],
                            defender_types=o_ent.types,
                            defender_base_hp=o_ent.base_stats["hp"],
                            defender_base_defense=def_base,
                            attacker_stat_override=m_off_override,
                            defender_def_override=om.exact_stats.get(def_key) if om.exact_stats else None,
                            defender_hp_override=om.hp_max,
                            attacker_stage=player_mon.stat_stages.get(stat_key, 0),
                            defender_stage=om.stat_stages.get(def_key, 0),
                            weather=session.field.weather,
                            terrain=session.field.terrain,
                            has_screen=has_screen,
                            battle_format=session.format,
                            defender_current_hp_pct=om.hp_pct,
                            is_doubles_spread=is_spread,
                            attacker_item=None,
                            defender_item=om.item,
                            attacker_ability=player_mon.ability,
                            defender_ability=om.ability,
                            attacker_status=player_mon.status,
                            defender_status=om.status,
                            attacker_item_consumed=False,
                            defender_item_consumed=om.item_consumed,
                            attacker_volatiles=player_mon.volatile_effects,
                            defender_volatiles=om.volatile_effects,
                        )
                        dmg["mega_name"] = m_ent.label(lang)
                        dmg["mega_pct_range"] = f"{m_dmg.min_pct}%-{m_dmg.max_pct}%"
                        dmg["mega_ko_summary"] = m_dmg.ko_at_current_hp or m_dmg.ko_summary
                    advice["damage_estimates"].append(dmg)

        return advice
