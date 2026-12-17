"""Structured user team roster storage, Champions Lv50 SP-to-stat calculator, and Showdown Paste parser."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db
from poke_helper.assistant.speed_calc import calc_champions_hp, calc_champions_stat

STAT_ORDER: tuple[str, ...] = ("hp", "atk", "def", "spa", "spd", "spe")


class StatBlock(BaseModel):
    """6-stat block supporting both exact Lv50 stats and Champions 0-32 SP spreads."""

    model_config = ConfigDict(populate_by_name=True)

    hp: int | None = None
    atk: int | None = None
    def_stat: int | None = Field(default=None, alias="def")
    spa: int | None = None
    spd: int | None = None
    spe: int | None = None

    def get(self, key: str) -> int | None:
        if key == "def":
            return self.def_stat
        return getattr(self, key, None)

    def set(self, key: str, value: int | None) -> None:
        if key == "def":
            self.def_stat = value
        else:
            setattr(self, key, value)

    def to_plain_dict(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for k in STAT_ORDER:
            v = self.get(k)
            if v is not None:
                out[k] = v
        return out


class UserPokemonBuild(BaseModel):
    slot: int = 1
    species: str  # canonical zh_hant
    dex_id: int | None = None
    form_id: int = 0
    item: str | None = None
    ability: str | None = None
    nature: str | None = None
    moves: list[str] = Field(default_factory=list)
    stats: StatBlock = Field(default_factory=StatBlock)
    sp_spread: StatBlock = Field(default_factory=StatBlock)
    notes: str = ""


class UserTeam(BaseModel):
    team_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    name: str = "我的對戰隊伍"
    format: Literal["singles", "doubles"] = "doubles"
    notes: str = ""
    members: list[UserPokemonBuild] = Field(default_factory=list)


def recompute_stats_from_sp(build: UserPokemonBuild, db: PokedexDB | None = None) -> UserPokemonBuild:
    """Compute Champions Lv50 exact stats from base_stats + sp_spread + nature."""
    db = db or get_pokedex_db()
    entry = db.pokemon_by_name.get(build.species)
    if not entry:
        p_ent, _ = db.match_pokemon(build.species)
        entry = p_ent
    if not entry:
        return build
    build.species = entry.zh_hant
    build.dex_id = entry.dex_id
    build.form_id = entry.form_id

    nat_entry = None
    if build.nature:
        nat_entry, _ = db.match_nature(build.nature, min_score=0.6)
        if nat_entry:
            build.nature = nat_entry.zh_hant

    for k in STAT_ORDER:
        sp_val = build.sp_spread.get(k)
        if sp_val is None:
            continue
        base = entry.base_stats[k]
        if k == "hp":
            build.stats.set(k, calc_champions_hp(base, sp_val))
        else:
            mult = 1.0
            if nat_entry:
                if nat_entry.plus == k:
                    mult = 1.1
                elif nat_entry.minus == k:
                    mult = 0.9
            build.stats.set(k, calc_champions_stat(base, sp_val, mult))
    return build


def build_member_computed_profile(
    member: UserPokemonBuild,
    db: PokedexDB | None = None,
    lang: str = "zh-Hant",
) -> dict[str, Any]:
    """Pre-compute Mega/Mega-Z stats, conditional speed scenarios & item/ability highlights."""
    from poke_helper.assistant.battle_mechanics import precompute_member_scenarios

    return precompute_member_scenarios(member, db or get_pokedex_db(), lang=lang)


def canonicalize_team(team: UserTeam, db: PokedexDB | None = None) -> UserTeam:
    """Normalize species/moves/items/abilities/natures to canonical zh_hant and fill missing stats from SP."""
    db = db or get_pokedex_db()
    for idx, m in enumerate(team.members):
        if m.slot <= 0:
            m.slot = idx + 1
        p_ent, _ = db.match_pokemon(m.species, min_score=0.52)
        if p_ent:
            m.species = p_ent.zh_hant
            m.dex_id = p_ent.dex_id
            m.form_id = p_ent.form_id
        if m.item:
            it, _ = db.match_item(m.item, min_score=0.55)
            if it:
                m.item = it.zh_hant
        if m.ability:
            ab, _ = db.match_ability(m.ability, min_score=0.55)
            if ab:
                m.ability = ab.zh_hant
        if m.nature:
            na, _ = db.match_nature(m.nature, min_score=0.55)
            if na:
                m.nature = na.zh_hant
        clean_moves: list[str] = []
        for mv in m.moves[:4]:
            if not mv or not mv.strip():
                continue
            mv_ent, _ = db.match_move(mv, min_score=0.55)
            clean_moves.append(mv_ent.zh_hant if mv_ent else mv.strip())
        m.moves = clean_moves

        # If SP spread was provided without explicit stats, calculate exact Champions Lv50 stats
        if m.stats.to_plain_dict() == {} and m.sp_spread.to_plain_dict() != {}:
            recompute_stats_from_sp(m, db)
    return team


def parse_showdown_paste(
    text: str,
    db: PokedexDB | None = None,
    team_name: str = "Showdown 導入隊伍",
    battle_format: Literal["singles", "doubles"] = "doubles",
) -> UserTeam:
    """Parse standard Pokémon Showdown paste text into a UserTeam."""
    db = db or get_pokedex_db()
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", text.strip()) if b.strip()]
    members: list[UserPokemonBuild] = []
    ev_key_map = {"hp": "hp", "atk": "atk", "def": "def", "spa": "spa", "spd": "spd", "spe": "spe"}

    for slot_idx, blk in enumerate(blocks[:6], start=1):
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        head = lines[0]
        species_part = head
        item_part = None
        if "@" in head:
            species_part, item_part = [x.strip() for x in head.split("@", 1)]
        species_part = re.sub(r"\s*\((?:M|F)\)\s*$", "", species_part).strip()
        m_nick = re.search(r"\(([^()]+)\)\s*$", species_part)
        if m_nick:
            species_part = m_nick.group(1).strip()

        p_ent, _ = db.match_pokemon(species_part, min_score=0.50)
        species_name = p_ent.zh_hant if p_ent else species_part

        item_name = None
        if item_part:
            it_ent, _ = db.match_item(item_part, min_score=0.55)
            item_name = it_ent.zh_hant if it_ent else item_part

        ability_name = None
        nature_name = None
        sp = StatBlock()
        moves: list[str] = []

        for ln in lines[1:]:
            if ln.lower().startswith("ability:"):
                raw_ab = ln.split(":", 1)[1].strip()
                ab_ent, _ = db.match_ability(raw_ab, min_score=0.55)
                ability_name = ab_ent.zh_hant if ab_ent else raw_ab
            elif ln.lower().endswith("nature"):
                raw_nat = ln.rsplit(" ", 1)[0].strip()
                na_ent, _ = db.match_nature(raw_nat, min_score=0.55)
                nature_name = na_ent.zh_hant if na_ent else raw_nat
            elif ln.lower().startswith("evs:"):
                for token in ln.split(":", 1)[1].split("/"):
                    m_ev = re.match(r"^\s*(\d+)\s+(hp|atk|def|spa|spd|spe)\s*$", token, flags=re.IGNORECASE)
                    if m_ev:
                        val = int(m_ev.group(1))
                        sk = ev_key_map[m_ev.group(2).lower()]
                        # Convert 0..252 EVs to 0..32 Champions SP (every 8 EVs = 1 SP after first 4)
                        sp_pts = 0 if val < 4 else min(32, 1 + (val - 4) // 8)
                        sp.set(sk, sp_pts)
            elif ln.startswith("-"):
                raw_mv = ln.lstrip("- ").strip()
                mv_ent, _ = db.match_move(raw_mv, min_score=0.55)
                moves.append(mv_ent.zh_hant if mv_ent else raw_mv)

        build = UserPokemonBuild(
            slot=slot_idx,
            species=species_name,
            dex_id=p_ent.dex_id if p_ent else None,
            form_id=p_ent.form_id if p_ent else 0,
            item=item_name,
            ability=ability_name,
            nature=nature_name,
            moves=moves[:4],
            sp_spread=sp,
        )
        recompute_stats_from_sp(build, db)
        members.append(build)

    return canonicalize_team(UserTeam(name=team_name, format=battle_format, members=members), db)


class TeamStore:
    """JSON persistence manager for user-configured Pokémon Champions teams."""

    def __init__(self, path: str | Path = "data/teams.json", db: PokedexDB | None = None) -> None:
        self.path = Path(path)
        self.db = db or get_pokedex_db()
        self.active_team_id: str | None = None
        self.teams: dict[str, UserTeam] = {}
        self.reload()

    def reload(self) -> None:
        self.teams.clear()
        self.active_team_id = None
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.active_team_id = raw.get("active_team_id")
        for t in raw.get("teams", []):
            try:
                team = UserTeam.model_validate(t)
                self.teams[team.team_id] = team
            except Exception:
                continue
        if self.active_team_id and self.active_team_id not in self.teams:
            self.active_team_id = next(iter(self.teams), None)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_team_id": self.active_team_id,
            "teams": [t.model_dump(by_alias=True) for t in self.teams.values()],
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_teams(self) -> list[UserTeam]:
        return list(self.teams.values())

    def get_team(self, team_id: str | None) -> UserTeam | None:
        if not team_id:
            return None
        return self.teams.get(team_id)

    def get_active_team(self) -> UserTeam | None:
        if self.active_team_id:
            return self.teams.get(self.active_team_id)
        return None

    def set_active_team(self, team_id: str | None) -> UserTeam | None:
        if team_id is None:
            self.active_team_id = None
            self.save()
            return None
        if team_id not in self.teams:
            raise KeyError(f"Unknown team_id: {team_id}")
        self.active_team_id = team_id
        self.save()
        return self.teams[team_id]

    def upsert_team(self, team: UserTeam, activate: bool = False) -> UserTeam:
        canonical = canonicalize_team(team, self.db)
        self.teams[canonical.team_id] = canonical
        if activate or self.active_team_id is None:
            self.active_team_id = canonical.team_id
        self.save()
        return canonical

    def delete_team(self, team_id: str) -> bool:
        if team_id not in self.teams:
            return False
        del self.teams[team_id]
        if self.active_team_id == team_id:
            self.active_team_id = next(iter(self.teams), None)
        self.save()
        return True

    def find_matching_team(
        self,
        species_names: list[str],
        battle_format: str | None = None,
    ) -> UserTeam | None:
        """Find saved team matching at least 3 species in Team Preview."""
        if not species_names or not self.teams:
            return None
        query_set = set(species_names)
        best_team: UserTeam | None = None
        best_score = (0, 0)
        for team in self.teams.values():
            team_species = {m.species for m in team.members}
            overlap = len(query_set & team_species)
            if overlap < min(3, len(query_set)):
                continue
            fmt_bonus = 1 if (battle_format and team.format == battle_format) else 0
            active_bonus = 1 if team.team_id == self.active_team_id else 0
            score = (overlap, fmt_bonus * 2 + active_bonus)
            if score > best_score:
                best_score = score
                best_team = team
        return best_team
