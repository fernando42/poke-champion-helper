"""High-level battle advisor combining live BattleSession, Pokédex, TypeChart, Speed, Damage, and pdetail Meta."""

from __future__ import annotations

from typing import Any

from poke_helper.assistant.damage_calc import calculate_damage
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db
from poke_helper.assistant.speed_calc import compare_speed_tiers
from poke_helper.assistant.type_chart import defensive_profile
from poke_helper.state.models import BattleSession


class BattleAdvisor:
    """Generates real-time competitive insight cards from the current BattleSession."""

    def __init__(self, db: PokedexDB | None = None, meta: MetaStatsStore | None = None) -> None:
        self.db = db or get_pokedex_db()
        self.meta = meta or MetaStatsStore(db=self.db)

    def build_advice(self, session: BattleSession) -> dict[str, Any]:
        player_mon = session.player_team.get(session.player_active) if session.player_active else None
        opp_mon = session.opponent_team.get(session.opponent_active) if session.opponent_active else None

        player_entry = self.db.pokemon_by_name.get(player_mon.name) if player_mon else None
        opp_entry = self.db.pokemon_by_name.get(opp_mon.name) if opp_mon else None

        advice: dict[str, Any] = {
            "player_active": player_mon.model_dump() if player_mon else None,
            "opponent_active": opp_mon.model_dump() if opp_mon else None,
            "player_types": list(player_entry.types) if player_entry else [],
            "opponent_types": list(opp_entry.types) if opp_entry else [],
            "opponent_weaknesses": defensive_profile(opp_entry.types) if opp_entry else None,
            "player_weaknesses": defensive_profile(player_entry.types) if player_entry else None,
            "speed_comparison": None,
            "damage_estimates": [],
            "opponent_meta": None,
            "meta_loaded_count": self.meta.entry_count,
        }

        if player_entry and opp_entry:
            speed = compare_speed_tiers(
                player_name=player_entry.zh_hant,
                player_base_spe=player_entry.base_stats["spe"],
                opp_name=opp_entry.zh_hant,
                opp_base_spe=opp_entry.base_stats["spe"],
                player_tailwind=session.field.player_tailwind,
                opp_tailwind=session.field.opponent_tailwind,
                player_paralyzed=(player_mon.status == "麻痺") if player_mon else False,
                opp_paralyzed=(opp_mon.status == "麻痺") if opp_mon else False,
                trick_room=session.field.trick_room,
            )
            advice["speed_comparison"] = speed.to_dict()

            # Compute quick damage estimates for player's visible moves against active opponent
            if player_mon:
                for mv in player_mon.moves:
                    m_entry = self.db.move_by_name.get(mv.name)
                    if not m_entry or m_entry.power <= 0:
                        continue
                    off_stat = player_entry.base_stats["atk"] if m_entry.category == "physical" else player_entry.base_stats["spa"]
                    def_stat = opp_entry.base_stats["def"] if m_entry.category == "physical" else opp_entry.base_stats["spd"]
                    dmg = calculate_damage(
                        move_name=m_entry.zh_hant,
                        move_type=m_entry.type,
                        move_category=m_entry.category,
                        move_power=m_entry.power,
                        attacker_types=player_entry.types,
                        attacker_base_offense=off_stat,
                        defender_types=opp_entry.types,
                        defender_base_hp=opp_entry.base_stats["hp"],
                        defender_base_defense=def_stat,
                    )
                    advice["damage_estimates"].append(dmg.to_dict())

        if opp_mon:
            revealed = [m.name for m in opp_mon.moves]
            dex_id = opp_mon.dex_id or (opp_entry.dex_id if opp_entry else None)
            form_id = opp_mon.form_id if opp_mon.dex_id else (opp_entry.form_id if opp_entry else 0)
            advice["opponent_meta"] = self.meta.get_pokemon_meta(dex_id, form_id, revealed_moves=revealed)

        return advice
