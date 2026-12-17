"""Pydantic data models for Pokémon Champions battle state and operation logs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class EventType(str, Enum):
    TEAM_PREVIEW = "team_preview"
    SWITCH_IN = "switch_in"
    SWITCH_OUT = "switch_out"
    MOVE_USED = "move_used"
    MEGA_EVOLVE = "mega_evolve"
    HP_CHANGE = "hp_change"
    FAINT = "faint"
    ITEM_REVEALED = "item_revealed"
    ABILITY_REVEALED = "ability_revealed"
    STATUS = "status"
    CRITICAL_HIT = "critical_hit"
    STAT_CHANGE = "stat_change"
    BATTLE_END = "battle_end"
    NOTE = "note"


class EventSource(str, Enum):
    LIVE = "live"
    HISTORY_MODAL = "history_modal"
    MANUAL = "manual"


class RevealedMove(BaseModel):
    name: str
    pp_used: int = 0
    pp_current: int | None = None
    pp_max: int | None = None


class PokemonBattleState(BaseModel):
    name: str
    dex_id: int | None = None
    form_id: int = 0
    side: Literal["player", "opponent"]
    is_active: bool = False
    is_fainted: bool = False
    is_mega: bool = False
    hp_current: int | None = None
    hp_max: int | None = None
    hp_pct: float = 100.0
    status: str | None = None
    item: str | None = None
    ability: str | None = None
    moves: list[RevealedMove] = Field(default_factory=list)
    stat_stages: dict[str, int] = Field(default_factory=dict)
    sp_spread: dict[str, int] = Field(default_factory=dict)
    base_species: str | None = None
    item_consumed: bool = False
    volatile_effects: list[str] = Field(default_factory=list)
    exact_stats: dict[str, int] = Field(default_factory=dict)
    nature: str | None = None
    notes: str = ""

    def record_move(self, move_name: str, pp_max: int | None = None, increment_used: bool = True) -> None:
        for mv in self.moves:
            if mv.name == move_name:
                if increment_used:
                    mv.pp_used += 1
                if pp_max is not None and mv.pp_max is None:
                    mv.pp_max = pp_max
                if mv.pp_max is not None and mv.pp_current is None:
                    mv.pp_current = max(0, mv.pp_max - mv.pp_used)
                return
        used = 1 if increment_used else 0
        cur = max(0, pp_max - used) if pp_max is not None else None
        self.moves.append(RevealedMove(name=move_name, pp_used=used, pp_current=cur, pp_max=pp_max))


class FieldState(BaseModel):
    weather: str | None = None
    weather_turns: str | None = None
    terrain: str | None = None
    terrain_turns: str | None = None
    trick_room: bool = False
    trick_room_turns: int | None = None
    player_tailwind: bool = False
    player_tailwind_turns: int | None = None
    opponent_tailwind: bool = False
    opponent_tailwind_turns: int | None = None
    player_reflect: bool = False
    player_light_screen: bool = False
    player_aurora_veil: bool = False
    opponent_reflect: bool = False
    opponent_light_screen: bool = False
    opponent_aurora_veil: bool = False


class OperationEvent(BaseModel):
    turn: int
    timestamp_s: float
    side: Literal["player", "opponent", "neutral"]
    event_type: EventType
    actor: str | None = None
    move: str | None = None
    action_order: int | None = None  # 1..4 execution order within the turn for MOVE_USED
    item: str | None = None
    ability: str | None = None
    hp_before: int | None = None
    hp_after: int | None = None
    hp_pct_before: float | None = None
    hp_pct_after: float | None = None
    detail: str
    source: EventSource = EventSource.LIVE


class SpeedProof(BaseModel):
    turn: int
    faster_side: Literal["player", "opponent"]
    faster_pokemon: str
    faster_move: str
    slower_side: Literal["player", "opponent"]
    slower_pokemon: str
    slower_move: str
    note: str


class BattleSession(BaseModel):
    session_id: str
    format: str = "singles"  # "singles" | "doubles"
    phase: Literal["preview", "command", "executing", "ended"] = "command"
    selecting_pokemon: str | None = None  # Active player Pokémon currently highlighted for command input
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ended_at: str | None = None
    turn: int = 1
    player_active: str | None = None
    opponent_active: str | None = None
    player_actives: list[str] = Field(default_factory=list)
    opponent_actives: list[str] = Field(default_factory=list)
    player_team: dict[str, PokemonBattleState] = Field(default_factory=dict)
    opponent_team: dict[str, PokemonBattleState] = Field(default_factory=dict)
    field: FieldState = Field(default_factory=FieldState)
    speed_proofs: list[SpeedProof] = Field(default_factory=list)
    events: list[OperationEvent] = Field(default_factory=list)
