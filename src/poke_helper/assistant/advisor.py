"""High-level battle advisor combining live BattleSession, Pokédex, TypeChart, Speed, Damage, and pdetail Meta."""

from __future__ import annotations

from typing import Any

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

        # Unified speed board (all active Pokémon sorted fastest -> slowest, reversed in Trick Room)
        speed_board: list[dict[str, Any]] = []
        for side, mons in (("player", player_mons), ("opponent", opp_mons)):
            tw = session.field.player_tailwind if side == "player" else session.field.opponent_tailwind
            for m in mons:
                ent = self.db.pokemon_by_name.get(m.name)
                if not ent:
                    continue
                exact_spe = m.exact_stats.get("spe")
                is_scarf = m.item == "講究圍巾"
                bench = compute_speed_benchmarks(
                    name=ent.label(lang),
                    base_speed=ent.base_stats["spe"],
                    tailwind=tw,
                    paralyzed=(m.status == "麻痺"),
                    exact_speed=exact_spe,
                    choice_scarf=is_scarf,
                ).to_dict()
                bench["side"] = side
                bench["hp_pct"] = m.hp_pct
                speed_board.append(bench)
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

        if player_entry and opp_entry:
            speed = compare_speed_tiers(
                player_name=player_entry.label(lang),
                player_base_spe=player_entry.base_stats["spe"],
                opp_name=opp_entry.label(lang),
                opp_base_spe=opp_entry.base_stats["spe"],
                player_tailwind=session.field.player_tailwind,
                opp_tailwind=session.field.opponent_tailwind,
                player_paralyzed=(player_mon.status == "麻痺") if player_mon else False,
                opp_paralyzed=(opp_mon.status == "麻痺") if opp_mon else False,
                trick_room=session.field.trick_room,
                player_exact_speed=player_mon.exact_stats.get("spe") if player_mon else None,
                player_choice_scarf=(player_mon.item == "講究圍巾") if player_mon else False,
            )
            advice["speed_comparison"] = speed.to_dict()

        # Quick damage estimates for command-selecting player Pokémon against ALL active opponents (1 or 2)
        if player_mon and player_entry and opp_mons:
            item_atk_mult = 1.0
            if player_mon.item == "生命寶珠":
                item_atk_mult = 1.3
            for om in opp_mons:
                o_ent = self.db.pokemon_by_name.get(om.name)
                if not o_ent:
                    continue
                for mv in player_mon.moves:
                    m_entry = self.db.move_by_name.get(mv.name)
                    if not m_entry or m_entry.power <= 0:
                        continue
                    stat_key = "atk" if m_entry.category == "physical" else "spa"
                    off_base = player_entry.base_stats[stat_key]
                    off_override = player_mon.exact_stats.get(stat_key)
                    def_base = o_ent.base_stats["def"] if m_entry.category == "physical" else o_ent.base_stats["spd"]
                    mv_item_mult = item_atk_mult
                    if player_mon.item == "講究頭帶" and m_entry.category == "physical":
                        mv_item_mult = 1.5
                    elif player_mon.item == "講究眼鏡" and m_entry.category == "special":
                        mv_item_mult = 1.5
                    is_spread = session.format == "doubles" and m_entry.target in ("all_opponents", "all_other_pokemon")
                    dmg = calculate_damage(
                        move_name=m_entry.label(lang),
                        move_type=m_entry.type,
                        move_category=m_entry.category,
                        move_power=m_entry.power,
                        attacker_types=player_entry.types,
                        attacker_base_offense=off_base,
                        defender_types=o_ent.types,
                        defender_base_hp=o_ent.base_stats["hp"],
                        defender_base_defense=def_base,
                        attacker_stat_override=off_override,
                        item_mult=mv_item_mult,
                        is_doubles_spread=is_spread,
                        is_burned=(player_mon.status == "灼傷"),
                    ).to_dict()
                    dmg["target_name"] = o_ent.label(lang)
                    dmg["is_spread"] = is_spread
                    advice["damage_estimates"].append(dmg)

        return advice
