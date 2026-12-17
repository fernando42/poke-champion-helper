"""Turn-by-turn battle state machine with live subtitle debouncing and History Modal reconciliation."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from poke_helper.assistant.battle_mechanics import (
    CONSUMABLE_ITEMS,
    compute_stats_for_entry,
    resolve_mega_entry,
)
from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db, normalize_ocr_text
from poke_helper.state.models import (
    BattleSession,
    EventSource,
    EventType,
    OperationEvent,
    PokemonBattleState,
    SpeedProof,
)
from poke_helper.vision.scene_classifier import SceneType

if TYPE_CHECKING:
    from poke_helper.state.team_store import TeamStore, UserTeam
    from poke_helper.vision.frame_parser import FrameObservation
    from poke_helper.vision.history_stitcher import HistoryLogEntry

# Non-zero priority moves (excluded from standard speed-order empirical proof)
_PRIORITY_MOVES: set[str] = {
    "守住", "看穿", "廣域防守", "快速防守", "幫助", "擊掌奇襲", "迎頭一擊",
    "神速", "水流噴射", "突襲", "子彈拳", "冰礫", "音速拳", "電光一閃",
    "影子偷襲", "青草滑梯", "迅雷", "戲法空間", "吹飛", "吼叫", "龍尾",
    "雙倍奉還", "鏡面反射", "雪崩", "看我嘛", "憤怒粉", "交換場地",
}


class BattleTracker:
    """Consumes FrameObservations and maintains an accurate, deduplicated BattleSession."""

    def __init__(
        self,
        db: PokedexDB | None = None,
        session_id: str | None = None,
        team_store: TeamStore | None = None,
    ) -> None:
        self.db = db or get_pokedex_db()
        self.team_store = team_store
        self.bound_team_id: str | None = None
        self._bound_team_species: set[str] = set()
        self._bound_team_dex_ids: set[int] = set()
        self.session = BattleSession(session_id=session_id or uuid.uuid4().hex[:12])
        self._format_source: str = "default"  # "default" | "team" | "visual_strong"
        self._had_command_select: bool = False
        self.just_ended: bool = False
        self._last_subtitle_norm: str = ""
        self._last_subtitle_ts: float = -999.0
        self._recent_event_keys: set[str] = set()
        self._in_command_select: bool = False
        self._had_move_execution_since_command: bool = False
        self._turn_move_counts: dict[int, int] = {}
        self._turn_normal_priority_order: dict[int, list[tuple[str, str, str]]] = {}
        self._pending_opp_hp: dict[str, float] = {}
        self._pending_opp_names: dict[int, tuple[str, int]] = {}

    def apply_user_team(self, team: UserTeam, override_format: bool = True) -> None:
        """Bind a user-configured UserTeam onto player_team, injecting exact Lv50 stats, nature, ability, item, and 4 moves."""
        self.bound_team_id = team.team_id
        self._bound_team_species = set()
        self._bound_team_dex_ids = set()
        if override_format and team.format in ("singles", "doubles"):
            self.session.format = team.format
            self._format_source = "team"
        for member in team.members:
            mon = self._ensure_pokemon("player", member.species)
            self._bound_team_species.add(mon.name)
            if mon.dex_id is not None:
                self._bound_team_dex_ids.add(mon.dex_id)
            if member.item:
                mon.item = member.item
            if member.ability:
                mon.ability = member.ability
            if member.nature:
                mon.nature = member.nature
            if member.notes:
                mon.notes = member.notes
            sp_plain = member.sp_spread.to_plain_dict()
            if sp_plain:
                mon.sp_spread.update(sp_plain)
            exact = member.stats.to_plain_dict()
            if exact:
                mon.exact_stats.update(exact)
                if "hp" in exact and mon.hp_max is None:
                    mon.hp_max = exact["hp"]
                    if mon.hp_current is None:
                        mon.hp_current = exact["hp"]
            for mv_name in member.moves[:4]:
                m_ent, _ = self.db.match_move(mv_name, min_score=0.55)
                canonical_mv = m_ent.zh_hant if m_ent else mv_name
                pp_max = m_ent.pp if m_ent else None
                mon.record_move(canonical_mv, pp_max=pp_max, increment_used=False)

    def reset(self, session_id: str | None = None) -> BattleSession:
        self.session = BattleSession(session_id=session_id or uuid.uuid4().hex[:12])
        self.bound_team_id = None
        self._bound_team_species.clear()
        self._bound_team_dex_ids.clear()
        self._format_source = "default"
        self._had_command_select = False
        self.just_ended = False
        self._last_subtitle_norm = ""
        self._last_subtitle_ts = -999.0
        self._recent_event_keys.clear()
        self._in_command_select = False
        self._had_move_execution_since_command = False
        self._turn_move_counts.clear()
        self._turn_normal_priority_order.clear()
        self._pending_opp_hp.clear()
        self._pending_opp_names.clear()
        if self.team_store:
            active = self.team_store.get_active_team()
            if active:
                self.apply_user_team(active)
        return self.session

    def has_battle_progressed(self) -> bool:
        """Return True once real in-battle activity (commands, opponent seen, or combat events) has happened."""
        if self._had_command_select or bool(self.session.opponent_team):
            return True
        return any(
            ev.event_type
            in (
                EventType.MOVE_USED,
                EventType.HP_CHANGE,
                EventType.FAINT,
                EventType.SWITCH_IN,
                EventType.MEGA_EVOLVE,
            )
            for ev in self.session.events
        )

    def _distinct_fainted_count(self, side: str) -> int:
        team = self.session.player_team if side == "player" else self.session.opponent_team
        keys: set[tuple[str, int | str]] = set()
        for mon in team.values():
            if not mon.is_fainted:
                continue
            keys.add(("dex", mon.dex_id) if mon.dex_id is not None else ("name", mon.name))
        return len(keys)

    def _mark_battle_ended(self, reason: str, timestamp_s: float) -> None:
        if self.session.ended_at is not None:
            return
        self.session.ended_at = datetime.now(timezone.utc).isoformat()
        self.session.phase = "ended"
        self.just_ended = True
        reason_labels = {
            "result_split_screen": "對局結束（偵測到勝負結算畫面）",
            "end_subtitle": "對局結束（偵測到勝負 / 投降字幕）",
            "rank_result_or_lobby": "對局結束（偵測到段位結算 / 返回大廳）",
            "opponent_all_fainted": "對局結束（對手參戰寶可夢全數倒下）",
            "player_all_fainted": "對局結束（我方參戰寶可夢全數倒下）",
        }
        self._add_event(
            OperationEvent(
                turn=self.session.turn,
                timestamp_s=timestamp_s,
                side="neutral",
                event_type=EventType.BATTLE_END,
                detail=reason_labels.get(reason, f"對局結束（{reason}）"),
                source=EventSource.LIVE,
            ),
            dedup_window_key=f"battle_end|{self.session.session_id}",
        )

    def finish(self) -> BattleSession:
        if self.session.ended_at is None:
            self.session.ended_at = datetime.now(timezone.utc).isoformat()
        self.session.phase = "ended"
        return self.session

    def _ensure_pokemon(self, side: str, name: str) -> PokemonBattleState:
        team = self.session.player_team if side == "player" else self.session.opponent_team
        entry, _ = self.db.match_pokemon(name, min_score=0.52)
        canonical = entry.zh_hant if entry else name
        if canonical in team:
            return team[canonical]
        # Reuse already Mega-evolved entry if HUD/subtitle still refers to its base species
        for existing in team.values():
            if existing.is_mega and (
                existing.base_species == canonical
                or (entry is not None and existing.dex_id is not None and existing.dex_id == entry.dex_id)
            ):
                return existing
        team[canonical] = PokemonBattleState(
            name=canonical,
            dex_id=entry.dex_id if entry else None,
            form_id=entry.form_id if entry else 0,
            side=side,  # type: ignore[arg-type]
            is_mega="超級" in canonical,
        )
        return team[canonical]

    def _resolve_player_hud_name(self, raw_name: str, conf: float = 1.0) -> str | None:
        """Constrain noisy player HUD OCR to the bound user team when available."""
        entry, _ = self.db.match_pokemon(raw_name, min_score=0.52)
        if not self._bound_team_species:
            return entry.zh_hant if entry else raw_name
        if entry and (entry.zh_hant in self._bound_team_species or entry.dex_id in self._bound_team_dex_ids):
            return entry.zh_hant
        # Fuzzy match directly against bound 6 species (prevents 大狃拉 -> 大牙狸 noise)
        q_norm = normalize_ocr_text(raw_name).lower()
        best_sp = None
        best_score = 0.0
        for sp in self._bound_team_species:
            sp_ent = self.db.pokemon_by_name.get(sp)
            cands = [sp]
            if sp_ent:
                cands.extend([sp_ent.zh_hans, sp_ent.en, sp_ent.ja, sp_ent.ko])
            for c in cands:
                if not c:
                    continue
                cn = normalize_ocr_text(c).lower()
                sc = SequenceMatcher(None, q_norm, cn).ratio()
                if sc > best_score:
                    best_score = sc
                    best_sp = sp
        if best_sp and best_score >= 0.55:
            return best_sp
        if conf < 0.88:
            return None
        return entry.zh_hant if entry else raw_name

    def _should_apply_hud_hp(
        self,
        mon: PokemonBattleState,
        hp_pct: float | None,
        hp_is_exact: bool,
        slot_key: str,
    ) -> bool:
        """Guard against voluntary-switch dark-bar 0% HP false positives."""
        if hp_pct is None or mon.is_fainted:
            return False
        if hp_is_exact:
            self._pending_opp_hp.pop(slot_key, None)
            return True
        # Pixel bar estimate ONLY: NEVER allow 0% (or <5%) dark frames to zero out an active Pokémon
        if hp_pct < 5.0:
            return False
        if mon.hp_pct == 100.0 and hp_pct >= 96.0:
            return False
        prev_cand = self._pending_opp_hp.get(slot_key)
        if prev_cand is not None and abs(prev_cand - hp_pct) <= 8.0:
            self._pending_opp_hp.pop(slot_key, None)
            return True
        if abs(mon.hp_pct - hp_pct) <= 12.0:
            self._pending_opp_hp.pop(slot_key, None)
            return True
        self._pending_opp_hp[slot_key] = hp_pct
        return False

    def _reconcile_actor_side(self, actor_name: str | None, side: str, raw: str) -> str:
        """Correct mis-colored History Modal pills when a bound user team makes ownership unambiguous."""
        if not self._bound_team_species or not actor_name or side != "player":
            return side
        ent = self.db.pokemon_by_name.get(actor_name)
        in_player = (
            actor_name in self._bound_team_species
            or (ent is not None and ent.dex_id in self._bound_team_dex_ids)
        )
        if in_player:
            return side
        explicit_player = any(k in raw for k in ("上吧", "我方", "Go!", "ゆけっ", "가랏"))
        if not explicit_player and (actor_name in self.session.opponent_team or bool(self.session.opponent_team)):
            return "opponent"
        return side

    def _set_active(self, side: str, name: str) -> PokemonBattleState:
        team = self.session.player_team if side == "player" else self.session.opponent_team
        mon = self._ensure_pokemon(side, name)
        actives = self.session.player_actives if side == "player" else self.session.opponent_actives
        if self.session.format == "doubles":
            if mon.name not in actives:
                actives.append(mon.name)
                if len(actives) > 2:
                    removed = actives.pop(0)
                    if removed in team:
                        team[removed].stat_stages.clear()
                        team[removed].volatile_effects.clear()
            for p in team.values():
                p.is_active = p.name in actives
        else:
            for prev_name in list(actives):
                if prev_name != mon.name and prev_name in team:
                    team[prev_name].stat_stages.clear()
                    team[prev_name].volatile_effects.clear()
            actives[:] = [mon.name]
            for p in team.values():
                p.is_active = p.name == mon.name
        if side == "player":
            self.session.player_active = mon.name
        else:
            self.session.opponent_active = mon.name
        return mon

    def _set_actives_list(self, side: str, names: list[str]) -> list[PokemonBattleState]:
        """Set the exact 1 (Singles) or 2 (Doubles) active Pokémon currently visible on the HUD."""
        team = self.session.player_team if side == "player" else self.session.opponent_team
        old_actives = list(self.session.player_actives if side == "player" else self.session.opponent_actives)
        mons = [self._ensure_pokemon(side, n) for n in names if n]
        canonical_names = []
        for m in mons:
            if m.name not in canonical_names:
                canonical_names.append(m.name)
        for old_n in old_actives:
            if old_n not in canonical_names and old_n in team:
                team[old_n].stat_stages.clear()
                team[old_n].volatile_effects.clear()
        for p in team.values():
            p.is_active = p.name in canonical_names
        if side == "player":
            self.session.player_actives = canonical_names
            if canonical_names:
                self.session.player_active = canonical_names[0]
        else:
            self.session.opponent_actives = canonical_names
            if canonical_names:
                self.session.opponent_active = canonical_names[0]
        return mons

    def _update_field_banner(self, banner_text: str) -> None:
        m_turns = re.search(r"(\d\s*/\s*\d)", banner_text)
        turns_str = m_turns.group(1).replace(" ", "") if m_turns else None
        low = banner_text.lower()
        for kws, label in [
            (("青草場地", "青草场地", "grassy terrain", "グラスフィールド", "그래스필드"), "青草場地"),
            (("電氣場地", "电气场地", "electric terrain", "エレキフィールド", "일렉트릭필드"), "電氣場地"),
            (("精神場地", "精神场地", "psychic terrain", "サイコフィールド", "사이코필드"), "精神場地"),
            (("薄霧場地", "薄雾场地", "misty terrain", "ミストフィールド", "미스트필드"), "薄霧場地"),
        ]:
            if any(k in banner_text or k in low for k in kws):
                self.session.field.terrain = label
                self.session.field.terrain_turns = turns_str
        for kws, label in [
            (("下雪", "snow", "ゆき", "눈"), "下雪"),
            (("下雨", "rain", "あめ", "비"), "下雨"),
            (("晴朗", "大晴天", "harsh sunlight", "にほんばれ", "쾌청"), "大晴天"),
            (("沙暴", "sandstorm", "すなあらし", "모래바람"), "沙暴"),
        ]:
            if any(k in banner_text or k in low for k in kws):
                self.session.field.weather = label
                self.session.field.weather_turns = turns_str
        if any(k in banner_text or k in low for k in ("戲法空間", "戏法空间", "trick room", "トリックルーム", "트릭룸")):
            self.session.field.trick_room = True

    def _add_event(self, event: OperationEvent, dedup_window_key: str | None = None) -> bool:
        key = dedup_window_key or (
            f"{event.turn}|{event.side}|{event.event_type.value}|"
            f"{event.actor or ''}|{event.move or ''}|{event.hp_after or ''}|{normalize_ocr_text(event.detail)[:18]}"
        )
        if key in self._recent_event_keys:
            # If History Modal confirms a live event, upgrade its source & exact numbers
            if event.source == EventSource.HISTORY_MODAL:
                for prev in reversed(self.session.events):
                    if (
                        prev.turn == event.turn
                        and prev.event_type == event.event_type
                        and prev.side == event.side
                        and prev.actor == event.actor
                        and prev.move == event.move
                    ):
                        prev.source = EventSource.HISTORY_MODAL
                        if event.hp_before is not None:
                            prev.hp_before = event.hp_before
                        if event.hp_after is not None:
                            prev.hp_after = event.hp_after
                        break
            return False
        self._recent_event_keys.add(key)
        self.session.events.append(event)
        return True

    def ingest(self, obs: FrameObservation) -> list[OperationEvent]:
        """Process one FrameObservation and return newly recorded OperationEvents."""
        before_count = len(self.session.events)
        self.just_ended = False

        # Once a battle is ended, ignore lingering post-match animations (only accept history sync if opened)
        if self.session.ended_at is not None:
            if obs.history_new_entries:
                self.reconcile_from_history(obs.history_new_entries, timestamp_s=obs.timestamp_s)
            return self.session.events[before_count:]

        # 0. Auto-detect battle format ("singles" vs "doubles") with team-vs-visual priority
        if obs.detected_format in ("singles", "doubles"):
            conf = getattr(obs, "detected_format_confidence", "strong")
            if conf == "strong":
                self.session.format = obs.detected_format
                self._format_source = "visual_strong"
            elif conf == "weak" and self._format_source == "default":
                if not (self.session.format == "doubles" and obs.detected_format == "singles"):
                    self.session.format = obs.detected_format

        if obs.field_banner_text:
            self._update_field_banner(obs.field_banner_text)

        # 1. Team Preview
        if obs.player_team_preview:
            names = []
            for pname, item_name in obs.player_team_preview:
                mon = self._ensure_pokemon("player", pname)
                if item_name and not mon.item:
                    mon.item = item_name
                names.append(mon.name)
            if self.team_store:
                current_team = self.team_store.get_team(self.bound_team_id)
                if current_team and len({m.species for m in current_team.members} & set(names)) >= min(3, len(names)):
                    matched_team = current_team
                else:
                    matched_team = self.team_store.find_matching_team(names, battle_format=self.session.format)
                if matched_team:
                    self.apply_user_team(matched_team, override_format=(self._format_source != "visual_strong"))
            self._add_event(
                OperationEvent(
                    turn=0,
                    timestamp_s=obs.timestamp_s,
                    side="player",
                    event_type=EventType.TEAM_PREVIEW,
                    detail=f"我方陣容預覽：{', '.join(names)}",
                    source=EventSource.LIVE,
                ),
                dedup_window_key="team_preview_player",
            )

        # 2. Explicit TurnPhase boundary:
        # In Doubles, toggling Left -> Right -> Cancel back to Left stays in COMMAND phase
        # and NEVER increments turn or logs fake actions. Turn advances ONLY after real
        # MOVE_USED execution occurred and the UI returns to COMMAND_SELECT.
        if obs.scene == SceneType.TEAM_PREVIEW:
            self.session.phase = "preview"
        elif obs.scene == SceneType.COMMAND_SELECT:
            self._had_command_select = True
            if not self._in_command_select and self._had_move_execution_since_command:
                self.session.turn += 1
                self._had_move_execution_since_command = False
            self._in_command_select = True
            self.session.phase = "command"
        elif obs.scene == SceneType.BATTLE_ACTION:
            self._in_command_select = False

        # 3. HUD active Pokémon & exact HP / PP tracking (supports 1v1 Singles and 2v2 Doubles)
        if obs.opponent_active_slots:
            confirmed_opp_slots = []
            for slot in obs.opponent_active_slots:
                if not slot.name:
                    continue
                ent, _ = self.db.match_pokemon(slot.name, min_score=0.52)
                cname = ent.zh_hant if ent else slot.name
                conf = getattr(slot, "name_confidence", 1.0)
                if conf < 0.85 and cname not in self.session.opponent_team and bool(self.session.opponent_actives):
                    prev_nm, cnt = self._pending_opp_names.get(slot.slot_index, ("", 0))
                    if prev_nm == cname and cnt >= 1:
                        confirmed_opp_slots.append((slot, cname))
                        self._pending_opp_names.pop(slot.slot_index, None)
                    else:
                        self._pending_opp_names[slot.slot_index] = (cname, 1)
                else:
                    self._pending_opp_names.pop(slot.slot_index, None)
                    confirmed_opp_slots.append((slot, cname))

            if confirmed_opp_slots:
                prev_opp_actives = set(self.session.opponent_actives)
                self._set_actives_list("opponent", [cname for _, cname in confirmed_opp_slots])
                for slot, cname in confirmed_opp_slots:
                    opp = self._ensure_pokemon("opponent", cname)
                    if opp.name not in prev_opp_actives:
                        self._add_event(
                            OperationEvent(
                                turn=self.session.turn,
                                timestamp_s=obs.timestamp_s,
                                side="opponent",
                                event_type=EventType.SWITCH_IN,
                                actor=opp.name,
                                detail=f"對手 派出了 {opp.name}",
                                source=EventSource.LIVE,
                            ),
                            dedup_window_key=f"send|{self.session.turn}|opponent|{opp.name}",
                        )
                    if self._should_apply_hud_hp(opp, slot.hp_pct, slot.hp_is_exact, f"opp_{slot.slot_index}"):
                        prev_pct = opp.hp_pct
                        assert slot.hp_pct is not None
                        opp.hp_pct = slot.hp_pct
                        if slot.hp_is_exact and prev_pct - opp.hp_pct >= 2.0:
                            self._add_event(
                                OperationEvent(
                                    turn=self.session.turn,
                                    timestamp_s=obs.timestamp_s,
                                    side="opponent",
                                    event_type=EventType.HP_CHANGE,
                                    actor=opp.name,
                                    hp_pct_before=prev_pct,
                                    hp_pct_after=opp.hp_pct,
                                    detail=f"對手 {opp.name} HP {prev_pct:.0f}% → {opp.hp_pct:.0f}%",
                                    source=EventSource.LIVE,
                                )
                            )
        elif obs.opponent_active_name:
            prev_opp_actives = set(self.session.opponent_actives)
            opp = self._set_active("opponent", obs.opponent_active_name)
            if opp.name not in prev_opp_actives:
                self._add_event(
                    OperationEvent(
                        turn=self.session.turn,
                        timestamp_s=obs.timestamp_s,
                        side="opponent",
                        event_type=EventType.SWITCH_IN,
                        actor=opp.name,
                        detail=f"對手 派出了 {opp.name}",
                        source=EventSource.LIVE,
                    ),
                    dedup_window_key=f"send|{self.session.turn}|opponent|{opp.name}",
                )
            if self._should_apply_hud_hp(opp, obs.opponent_hp_pct, obs.opponent_hp_is_exact, "opp_0"):
                prev_pct = opp.hp_pct
                assert obs.opponent_hp_pct is not None
                opp.hp_pct = obs.opponent_hp_pct
                if obs.opponent_hp_is_exact and prev_pct - opp.hp_pct >= 2.0:
                    self._add_event(
                        OperationEvent(
                            turn=self.session.turn,
                            timestamp_s=obs.timestamp_s,
                            side="opponent",
                            event_type=EventType.HP_CHANGE,
                            actor=opp.name,
                            hp_pct_before=prev_pct,
                            hp_pct_after=opp.hp_pct,
                            detail=f"對手 {opp.name} HP {prev_pct:.0f}% → {opp.hp_pct:.0f}%",
                            source=EventSource.LIVE,
                        )
                    )
        elif obs.opponent_hp_pct is not None and obs.opponent_hp_is_exact and self.session.opponent_active:
            opp = self.session.opponent_team[self.session.opponent_active]
            opp.hp_pct = obs.opponent_hp_pct

        if obs.player_active_slots:
            resolved_pl_slots: list[tuple[Any, str]] = []
            for slot in obs.player_active_slots:
                if not slot.name:
                    continue
                rname = self._resolve_player_hud_name(slot.name, getattr(slot, "name_confidence", 1.0))
                if rname:
                    resolved_pl_slots.append((slot, rname))
            if resolved_pl_slots:
                self._set_actives_list("player", [rname for _, rname in resolved_pl_slots])
            cmd_owner: PokemonBattleState | None = None
            for slot, rname in resolved_pl_slots:
                pl = self._ensure_pokemon("player", rname)
                if slot.is_selecting_command:
                    cmd_owner = pl
                    self.session.player_active = pl.name
                    self.session.selecting_pokemon = pl.name
                if slot.hp_current is not None and slot.hp_max is not None:
                    prev_cur = pl.hp_current
                    pl.hp_current = slot.hp_current
                    pl.hp_max = slot.hp_max
                    pl.hp_pct = round(100.0 * slot.hp_current / max(slot.hp_max, 1), 1)
                    if prev_cur is not None and prev_cur != slot.hp_current:
                        self._add_event(
                            OperationEvent(
                                turn=self.session.turn,
                                timestamp_s=obs.timestamp_s,
                                side="player",
                                event_type=EventType.HP_CHANGE,
                                actor=pl.name,
                                hp_before=prev_cur,
                                hp_after=slot.hp_current,
                                detail=f"我方 {pl.name} HP {prev_cur} → {slot.hp_current}/{slot.hp_max}",
                                source=EventSource.LIVE,
                            )
                        )
                elif slot.hp_pct is not None and slot.hp_pct >= 5.0:
                    pl.hp_pct = slot.hp_pct
            if cmd_owner is None and resolved_pl_slots:
                cmd_owner = self._ensure_pokemon("player", resolved_pl_slots[0][1])
            if cmd_owner is not None:
                for mv_obs in obs.player_moves:
                    existing = next((m for m in cmd_owner.moves if m.name == mv_obs.name), None)
                    if existing is None:
                        cmd_owner.record_move(mv_obs.name, pp_max=mv_obs.pp_max, increment_used=False)
                        existing = cmd_owner.moves[-1]
                    if mv_obs.pp_current is not None:
                        if existing.pp_current is not None and mv_obs.pp_current < existing.pp_current:
                            existing.pp_used += existing.pp_current - mv_obs.pp_current
                        existing.pp_current = mv_obs.pp_current
                    if mv_obs.pp_max is not None:
                        existing.pp_max = mv_obs.pp_max
        elif obs.player_active_name:
            rname = self._resolve_player_hud_name(obs.player_active_name)
            if rname:
                pl = self._set_active("player", rname)
                if obs.player_hp_current is not None and obs.player_hp_max is not None:
                    prev_cur = pl.hp_current
                    pl.hp_current = obs.player_hp_current
                    pl.hp_max = obs.player_hp_max
                    pl.hp_pct = round(100.0 * obs.player_hp_current / max(obs.player_hp_max, 1), 1)
                    if prev_cur is not None and prev_cur != obs.player_hp_current:
                        self._add_event(
                            OperationEvent(
                                turn=self.session.turn,
                                timestamp_s=obs.timestamp_s,
                                side="player",
                                event_type=EventType.HP_CHANGE,
                                actor=pl.name,
                                hp_before=prev_cur,
                                hp_after=obs.player_hp_current,
                                detail=f"我方 {pl.name} HP {prev_cur} → {obs.player_hp_current}/{obs.player_hp_max}",
                                source=EventSource.LIVE,
                            )
                        )
                elif obs.player_hp_pct is not None and obs.player_hp_pct >= 5.0:
                    pl.hp_pct = obs.player_hp_pct

                # Update player moves & detect PP decrements
                for mv_obs in obs.player_moves:
                    existing = next((m for m in pl.moves if m.name == mv_obs.name), None)
                    if existing is None:
                        pl.record_move(mv_obs.name, pp_max=mv_obs.pp_max, increment_used=False)
                        existing = pl.moves[-1]
                    if mv_obs.pp_current is not None:
                        if existing.pp_current is not None and mv_obs.pp_current < existing.pp_current:
                            existing.pp_used += existing.pp_current - mv_obs.pp_current
                        existing.pp_current = mv_obs.pp_current
                    if mv_obs.pp_max is not None:
                        existing.pp_max = mv_obs.pp_max

        # 4. Live Battle Subtitle parsing (with temporal debounce)
        if obs.subtitle_text:
            norm = normalize_ocr_text(obs.subtitle_text)
            if norm != self._last_subtitle_norm or (obs.timestamp_s - self._last_subtitle_ts) > 2.2:
                self._last_subtitle_norm = norm
                self._last_subtitle_ts = obs.timestamp_s
                self._parse_event_sentence(
                    text=obs.subtitle_text,
                    turn=self.session.turn,
                    timestamp_s=obs.timestamp_s,
                    hint_side=None,
                    tag="",
                    source=EventSource.LIVE,
                )

        # 5. In-Battle History Modal Ground-Truth Reconciliation
        if obs.history_new_entries:
            self.reconcile_from_history(obs.history_new_entries, timestamp_s=obs.timestamp_s)

        # 6. End-of-battle detection (visual result screen / subtitle OR all-fainted rule)
        if self.session.ended_at is None and self.has_battle_progressed():
            end_sig = getattr(obs, "battle_ended_signal", None)
            if end_sig:
                self._mark_battle_ended(end_sig, obs.timestamp_s)
            else:
                bring_limit = 4 if self.session.format == "doubles" else 3
                if self._distinct_fainted_count("opponent") >= bring_limit:
                    self._mark_battle_ended("opponent_all_fainted", obs.timestamp_s)
                elif self._distinct_fainted_count("player") >= bring_limit:
                    self._mark_battle_ended("player_all_fainted", obs.timestamp_s)

        return self.session.events[before_count:]

    def reconcile_from_history(self, entries: list[HistoryLogEntry], timestamp_s: float = 0.0) -> int:
        """Reconcile structured entries parsed from the in-battle History Modal (< 回合 N >)."""
        added = 0
        for entry in entries:
            if entry.turn > self.session.turn:
                self.session.turn = entry.turn
            before = len(self.session.events)
            self._parse_event_sentence(
                text=entry.text,
                turn=entry.turn,
                timestamp_s=timestamp_s,
                hint_side=entry.side if entry.side in ("player", "opponent") else None,
                tag=entry.tag,
                source=EventSource.HISTORY_MODAL,
            )
            if len(self.session.events) > before:
                added += 1
        return added

    def _parse_event_sentence(
        self,
        text: str,
        turn: int,
        timestamp_s: float,
        hint_side: str | None,
        tag: str,
        source: EventSource,
    ) -> bool:
        """Parse one Traditional Chinese Pokémon Champions battle sentence into a structured event."""
        raw = text.strip()
        norm = normalize_ocr_text(raw)
        if len(norm) < 3:
            return False

        is_opp_text = (
            raw.startswith(("對手", "对手", "相手の", "상대 ", "The opposing "))
            or any(k in raw for k in ("對手的", "对手的", "相手の", "The opposing ", "상대 "))
        )
        side = hint_side or ("opponent" if is_opp_text else "player")

        # Pattern 1: Exact numeric OR percentage HP change from History Modal ("貓鼬斬 HP 167→7" / "幽尾玄魚 HP 100%→0%")
        m_hp_pct = re.search(r"HP\s*(\d{1,3})\s*%\s*[→一\-~>]+\s*(\d{1,3})\s*%", raw, flags=re.IGNORECASE)
        if m_hp_pct:
            pct_b, pct_a = float(m_hp_pct.group(1)), float(m_hp_pct.group(2))
            prefix = raw[: m_hp_pct.start()].strip()
            p_entry, _ = self.db.match_pokemon(prefix)
            actor = p_entry.zh_hant if p_entry else (self.session.player_active if side == "player" else self.session.opponent_active)
            if actor:
                mon = self._ensure_pokemon(side, actor)
                mon.hp_pct = pct_a
                if pct_a <= 0.0:
                    mon.is_fainted = True
            return self._add_event(
                OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side=side,  # type: ignore[arg-type]
                    event_type=EventType.HP_CHANGE,
                    actor=actor,
                    hp_pct_before=pct_b,
                    hp_pct_after=pct_a,
                    detail=f"{actor or '寶可夢'} HP {pct_b:.0f}% → {pct_a:.0f}%",
                    source=source,
                ),
                dedup_window_key=f"hp_pct|{turn}|{side}|{actor or ''}|{int(pct_a)}",
            )

        m_hp = re.search(r"HP\s*(\d{1,3})\s*[→一\-~>]+\s*(\d{1,3})", raw, flags=re.IGNORECASE)
        if m_hp or "HP減" in norm or "HP减" in raw:
            if m_hp:
                hp_b, hp_a = int(m_hp.group(1)), int(m_hp.group(2))
                prefix = raw[: m_hp.start()].strip()
                p_entry, _ = self.db.match_pokemon(prefix)
                actor = p_entry.zh_hant if p_entry else (self.session.player_active if side == "player" else self.session.opponent_active)
                if actor:
                    mon = self._ensure_pokemon(side, actor)
                    mon.hp_current = hp_a
                    if mon.hp_max is None and hp_b > 0:
                        mon.hp_max = hp_b
                    if mon.hp_max:
                        mon.hp_pct = round(100.0 * hp_a / mon.hp_max, 1)
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=side,  # type: ignore[arg-type]
                        event_type=EventType.HP_CHANGE,
                        actor=actor,
                        hp_before=hp_b,
                        hp_after=hp_a,
                        detail=f"{actor or '寶可夢'} HP {hp_b} → {hp_a}",
                        source=source,
                    )
                )

        # Pattern 2: Mega Evolution (zh-Hant / zh-Hans / en / ja / ko) -> In-place upgrade!
        m_mega = (
            re.search(r"(?:[對对]手的)?(.+?)(?:超[級级][進进]化成了|超[級级][進进]化)\s*(.+)", raw)
            or re.search(r"(?:The opposing\s+)?(.+?)\s+has Mega Evolved into\s+(.+)", raw, flags=re.IGNORECASE)
            or re.search(r"(?:相手の)?(.+?)は\s*(.+?)にメガシンカした", raw)
            or re.search(r"(?:상대\s+)?(.+?)(?:은|는)\s+(.+?)(?:으로|로)\s*메가진화했다", raw)
        )
        if m_mega:
            base_entry, _ = self.db.match_pokemon(m_mega.group(1))
            mega_entry, _ = self.db.match_pokemon(m_mega.group(2))
            team = self.session.player_team if side == "player" else self.session.opponent_team
            actives = self.session.player_actives if side == "player" else self.session.opponent_actives

            # Locate existing base Pokémon to upgrade in-place (preserving HP, moves, item, SP, stages)
            existing_key: str | None = None
            if base_entry and base_entry.zh_hant in team:
                existing_key = base_entry.zh_hant
            elif base_entry:
                for k, cand in team.items():
                    if cand.dex_id == base_entry.dex_id and not cand.is_mega:
                        existing_key = k
                        break

            # If player's base Pokémon holds a Mega Stone (e.g. Garchompite Z) and OCR omitted 'Z', resolve exact Mega Z entry!
            if existing_key and team[existing_key].item:
                stone_mega = resolve_mega_entry(base_entry or self.db.pokemon_by_name.get(existing_key), team[existing_key].item, self.db)
                if stone_mega is not None:
                    mega_entry = stone_mega

            mega_name = mega_entry.zh_hant if mega_entry else (
                f"超級{base_entry.zh_hant}" if base_entry else m_mega.group(2).strip("！! ")
            )

            if existing_key and existing_key != mega_name:
                mon = team.pop(existing_key)
                old_exact = dict(mon.exact_stats)
                mon.base_species = existing_key
                mon.name = mega_name
                mon.is_mega = True
                if mega_entry:
                    mon.dex_id = mega_entry.dex_id
                    mon.form_id = mega_entry.form_id
                    fb_ent = base_entry or self.db.pokemon_by_name.get(existing_key)
                    new_stats = compute_stats_for_entry(
                        mega_entry,
                        sp_spread=mon.sp_spread,
                        nature_name=mon.nature,
                        db=self.db,
                        fallback_base_entry=fb_ent,
                        fallback_base_stats=old_exact,
                    )
                    if new_stats:
                        mon.exact_stats.update(new_stats)
                team[mega_name] = mon
                actives[:] = [mega_name if a == existing_key else a for a in actives]
                if side == "player":
                    if self.session.player_active == existing_key:
                        self.session.player_active = mega_name
                    if self.session.selecting_pokemon == existing_key:
                        self.session.selecting_pokemon = mega_name
                else:
                    if self.session.opponent_active == existing_key:
                        self.session.opponent_active = mega_name
                mon = self._set_active(side, mega_name)
            else:
                mon = self._set_active(side, mega_name)
                mon.is_mega = True

            return self._add_event(
                OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side=side,  # type: ignore[arg-type]
                    event_type=EventType.MEGA_EVOLVE,
                    actor=mon.name,
                    detail=f"{'對手' if side == 'opponent' else '我方'} {mon.name} 超級進化！",
                    source=source,
                ),
                dedup_window_key=f"mega|{side}|{mon.name}",
            )

        # Pattern 3: Move used (zh-Hant / zh-Hans / en / ja / ko)
        m_move = (
            re.search(r"(?:[對对]手的)?(.+?)使出了\s*(.+)", raw)
            or re.search(r"(?:The opposing\s+)?(.+?)\s+used\s+(.+)", raw, flags=re.IGNORECASE)
            or re.search(r"(?:相手の)?(.+?)の\s*(.+?)[！!]", raw)
            or re.search(r"(?:상대\s+)?(.+?)의\s+(.+?)[！!]", raw)
        )
        if m_move:
            raw_actor, raw_move = m_move.group(1).strip(), m_move.group(2).strip("！!。 ")
            p_entry, _ = self.db.match_pokemon(raw_actor)
            m_entry, _ = self.db.match_move(raw_move)
            if p_entry or m_entry:
                if p_entry:
                    side = self._reconcile_actor_side(p_entry.zh_hant, side, raw)
                actor_name = p_entry.zh_hant if p_entry else (
                    self.session.opponent_active if side == "opponent" else self.session.player_active
                )
                move_name = m_entry.zh_hant if m_entry else raw_move
                order_num = self._turn_move_counts.get(turn, 0) + 1
                ev = OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side=side,  # type: ignore[arg-type]
                    event_type=EventType.MOVE_USED,
                    actor=actor_name,
                    move=move_name,
                    action_order=order_num,
                    detail=f"#{order_num} {'對手' if side == 'opponent' else '我方'} {actor_name or '?'} 使出了 {move_name}",
                    source=source,
                )
                # Deduplicate across live + history modal on (turn, side, actor, move)
                added = self._add_event(
                    ev,
                    dedup_window_key=f"move|{turn}|{side}|{actor_name or ''}|{move_name}",
                )
                if actor_name:
                    mon = self._set_active(side, actor_name)
                    if added:
                        self._turn_move_counts[turn] = order_num
                        if source == EventSource.LIVE:
                            self._had_move_execution_since_command = True
                            self.session.phase = "executing"
                        mon.record_move(move_name, pp_max=m_entry.pp if m_entry else None, increment_used=True)
                        # Empirical same-priority speed proof across opposing sides
                        is_priority = (m_entry.priority != 0) if m_entry is not None else (move_name in _PRIORITY_MOVES)
                        if not is_priority and not self.session.field.trick_room:
                            prev_list = self._turn_normal_priority_order.setdefault(turn, [])
                            for prev_side, prev_actor, prev_move in prev_list:
                                if prev_side != side and prev_actor and actor_name:
                                    proof_key = f"sp|{turn}|{prev_actor}|{actor_name}"
                                    if proof_key not in self._recent_event_keys:
                                        self._recent_event_keys.add(proof_key)
                                        self.session.speed_proofs.append(
                                            SpeedProof(
                                                turn=turn,
                                                faster_side=prev_side,  # type: ignore[arg-type]
                                                faster_pokemon=prev_actor,
                                                faster_move=prev_move,
                                                slower_side=side,  # type: ignore[arg-type]
                                                slower_pokemon=actor_name,
                                                slower_move=move_name,
                                                note=(
                                                    f"T{turn} 實戰確認：{'對手' if prev_side == 'opponent' else '我方'} "
                                                    f"{prev_actor} ({prev_move}) 先於 "
                                                    f"{'對手' if side == 'opponent' else '我方'} {actor_name} ({move_name}) 出手"
                                                ),
                                            )
                                        )
                            prev_list.append((side, actor_name, move_name))
                return added

        # Pattern 4b: Voluntary Switch-Out (preserves HP%, clears active & stat stages)
        m_withdraw = (
            re.search(r"(?:[對对]手)?收回了\s*(.+)", raw)
            or re.search(r"(?:回來吧|回来吧|退回了)[！!]?\s*(.+)", raw)
            or re.search(r"(.+?)\s*(?:回到了|退回了).*球", raw)
            or re.search(r"(?:The opposing trainer\s+)?withdrew\s+(.+)", raw, flags=re.IGNORECASE)
            or re.search(r"Come back,?\s+(.+)", raw, flags=re.IGNORECASE)
            or re.search(r"(.+?)(?:をひっこめた|もどれ)", raw)
            or re.search(r"(.+?)(?:을|를)\s*불러들였다|돌아와\s*(.+)", raw)
        )
        if m_withdraw:
            target_raw = next((g for g in m_withdraw.groups() if g), "")
            p_entry, _ = self.db.match_pokemon(target_raw)
            if p_entry:
                is_player_back = any(k in raw for k in ("回來吧", "回来吧", "Come back", "もどれ", "돌아와"))
                out_side = hint_side or ("player" if is_player_back else side)
                out_side = self._reconcile_actor_side(p_entry.zh_hant, out_side, raw)
                mon = self._ensure_pokemon(out_side, p_entry.zh_hant)
                mon.is_active = False
                mon.stat_stages.clear()
                mon.volatile_effects.clear()
                actives = self.session.player_actives if out_side == "player" else self.session.opponent_actives
                if mon.name in actives:
                    actives.remove(mon.name)
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=out_side,  # type: ignore[arg-type]
                        event_type=EventType.SWITCH_OUT,
                        actor=mon.name,
                        detail=f"{'對手' if out_side == 'opponent' else '我方'} 收回了 {mon.name}（保留 {mon.hp_pct:.0f}% HP）",
                        source=source,
                    ),
                    dedup_window_key=f"withdraw|{turn}|{out_side}|{mon.name}",
                )

        # Pattern 4: Switch-in (zh-Hant / zh-Hans / en / ja / ko)
        m_send = (
            re.search(r"(?:派出了|上吧[！!]?)\s*(.+)", raw)
            or re.search(r"(?:sent out|Go!)\s+(.+)", raw, flags=re.IGNORECASE)
            or re.search(r"(?:ゆけっ[！!]?\s*|は\s*)(.+?)(?:をくりだした|[！!])", raw)
            or re.search(r"(?:가랏[！!]?\s*|내보냈다\s*)(.+)", raw)
        )
        if m_send:
            p_entry, _ = self.db.match_pokemon(m_send.group(1))
            if p_entry:
                is_player_send = any(k in raw for k in ("上吧", "Go!", "ゆけっ", "가랏"))
                send_side = hint_side or ("player" if is_player_send else "opponent")
                send_side = self._reconcile_actor_side(p_entry.zh_hant, send_side, raw)
                mon = self._set_active(send_side, p_entry.zh_hant)
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=send_side,  # type: ignore[arg-type]
                        event_type=EventType.SWITCH_IN,
                        actor=mon.name,
                        detail=f"{'對手' if send_side == 'opponent' else '我方'} 派出了 {mon.name}",
                        source=source,
                    ),
                    dedup_window_key=f"send|{turn}|{send_side}|{mon.name}",
                )

        # Pattern 5: Faint (zh-Hant / zh-Hans / en / ja / ko)
        m_faint = (
            re.search(r"(?:[對对]手的)?(.+?)倒下了", raw)
            or re.search(r"(?:The opposing\s+)?(.+?)\s+fainted", raw, flags=re.IGNORECASE)
            or re.search(r"(?:相手の)?(.+?)はたおれた", raw)
            or re.search(r"(?:상대\s+)?(.+?)(?:은|는)\s*쓰러졌다", raw)
        )
        if m_faint:
            p_entry, _ = self.db.match_pokemon(m_faint.group(1))
            if p_entry:
                mon = self._ensure_pokemon(side, p_entry.zh_hant)
                mon.is_fainted = True
                mon.hp_pct = 0.0
                mon.hp_current = 0
                # Also mark Mega variant fainted and remove from active slots
                team = self.session.player_team if side == "player" else self.session.opponent_team
                actives = self.session.player_actives if side == "player" else self.session.opponent_actives
                for other in team.values():
                    if other.name == mon.name or (other.dex_id is not None and other.dex_id == mon.dex_id):
                        other.is_fainted = True
                        other.is_active = False
                        other.hp_pct = 0.0
                        other.hp_current = 0
                        if other.name in actives:
                            actives.remove(other.name)
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=side,  # type: ignore[arg-type]
                        event_type=EventType.FAINT,
                        actor=mon.name,
                        detail=f"{'對手' if side == 'opponent' else '我方'} {mon.name} 倒下了",
                        source=source,
                    ),
                    dedup_window_key=f"faint|{side}|{mon.name}",
                )

        # Pattern 6: Held item revealed / consumed ("貓鼬斬使用了 劇毒寶珠！" / "大狃拉的 白色香草 恢復了能力！")
        m_item_use = (
            re.search(r"(?:[對对]手的)?(.+?)(?:使用了|因|的)\s*(.+?)(?:[！!]|而|恢復|恢复|$)", raw)
        )
        if m_item_use and (
            "持有物" in tag
            or any(k in norm for k in ("寶珠", "果", "東西", "披帶", "香草", "氣球", "頭盔", "按鍵", "能量"))
        ):
            i_entry, _ = self.db.match_item(m_item_use.group(2))
            if i_entry:
                p_entry, _ = self.db.match_pokemon(m_item_use.group(1))
                eff_side = self._reconcile_actor_side(p_entry.zh_hant, side, raw) if p_entry else side
                actor_name = p_entry.zh_hant if p_entry else (
                    self.session.opponent_active if eff_side == "opponent" else self.session.player_active
                )
                if actor_name:
                    mon = self._ensure_pokemon(eff_side, actor_name)
                    mon.item = i_entry.zh_hant
                    if i_entry.zh_hant in CONSUMABLE_ITEMS or any(
                        k in raw for k in ("吃掉了", "用掉了", "恢復了", "恢复了", "發動後消失")
                    ):
                        mon.item_consumed = True
                        if i_entry.zh_hant == "白色香草":
                            for sk in list(mon.stat_stages.keys()):
                                if mon.stat_stages[sk] < 0:
                                    mon.stat_stages[sk] = 0
                        if mon.ability == "輕裝" and "unburden" not in mon.volatile_effects:
                            mon.volatile_effects.append("unburden")
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=eff_side,  # type: ignore[arg-type]
                        event_type=EventType.ITEM_REVEALED,
                        actor=actor_name,
                        item=i_entry.zh_hant,
                        detail=f"{actor_name or '?'} 觸發持有物：{i_entry.zh_hant}",
                        source=source,
                    ),
                    dedup_window_key=f"item|{turn}|{eff_side}|{actor_name or ''}|{i_entry.zh_hant}",
                )

        # Pattern 7: Critical hit (5 languages)
        if any(k in raw.lower() for k in ("要害", "critical hit", "急所", "급소")):
            return self._add_event(
                OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side="neutral",
                    event_type=EventType.CRITICAL_HIT,
                    detail="擊中了要害！",
                    source=source,
                ),
                dedup_window_key=f"crit|{turn}",
            )

        # Pattern 8: Status condition
        for kw, status_label in [("劇毒", "劇毒"), ("中毒", "中毒"), ("毒的傷害", "毒傷"), ("灼傷", "灼傷"), ("麻痺", "麻痺"), ("睡著", "睡眠")]:
            if kw in norm or kw in raw:
                actor_name = None
                # Cross-reference held item ownership (e.g. "因劇毒寶珠而中劇毒了" -> Pokémon holding 劇毒寶珠)
                team = self.session.opponent_team if side == "opponent" else self.session.player_team
                for candidate in team.values():
                    if candidate.item and normalize_ocr_text(candidate.item) in norm:
                        actor_name = candidate.name
                        self._set_active(side, actor_name)
                        break
                if actor_name is None:
                    actor_name = self.session.opponent_active if side == "opponent" else self.session.player_active
                if actor_name:
                    self._ensure_pokemon(side, actor_name).status = "劇毒" if status_label == "毒傷" else status_label
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=side,  # type: ignore[arg-type]
                        event_type=EventType.STATUS,
                        actor=actor_name,
                        detail=f"{actor_name or ''} {status_label}（{raw}）".strip(),
                        source=source,
                    ),
                    dedup_window_key=f"status|{turn}|{side}|{status_label}",
                )

        # Pattern 9: Stat changes + Flash Fire activation
        if "火焰威力提高" in raw or "firepower rose" in raw.lower():
            actor_name = self.session.opponent_active if side == "opponent" else self.session.player_active
            m_ff = re.match(r"^(?:[對对]手的)?(.+?)的", raw)
            if m_ff:
                p_ent, _ = self.db.match_pokemon(m_ff.group(1))
                if p_ent:
                    side = self._reconcile_actor_side(p_ent.zh_hant, side, raw)
                    actor_name = p_ent.zh_hant
            if actor_name:
                mon = self._ensure_pokemon(side, actor_name)
                mon.ability = "引火"
                if "flash_fire" not in mon.volatile_effects:
                    mon.volatile_effects.append("flash_fire")
            return self._add_event(
                OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side=side,  # type: ignore[arg-type]
                    event_type=EventType.ABILITY_REVEALED,
                    actor=actor_name,
                    ability="引火",
                    detail=f"{actor_name or '?'} 引火發動（火系威力 1.5x）",
                    source=source,
                ),
                dedup_window_key=f"ff|{turn}|{side}|{actor_name or ''}",
            )

        if any(k in raw for k in ("降低了", "提高了", "大幅降低", "大幅提高", "劇烈降低", "剧烈提高", "降低了！", "提高了！")) or re.search(
            r"\b(?:fell|rose|harshly fell|sharply rose)\b", raw, flags=re.IGNORECASE
        ):
            is_drop = any(k in raw for k in ("降低", "fell"))
            mag = 3 if any(k in raw for k in ("劇烈", "剧烈", "drastically", "severely")) else (
                2 if any(k in raw for k in ("大幅", "harshly", "sharply")) else 1
            )
            delta = -mag if is_drop else mag
            direction = "降低" if is_drop else "提高"

            stat_hits: list[str] = []
            for kws, skey in (
                (("特攻", "sp. atk", "とくこう", "특수공격"), "spa"),
                (("特防", "sp. def", "とくぼう", "특수방어"), "spd"),
                (("攻擊", "攻击", "attack", "こうげき", "공격"), "atk"),
                (("防禦", "防御", "defense", "ぼうぎょ", "방어"), "def"),
                (("速度", "speed", "すばやさ", "스피드"), "spe"),
            ):
                if any(kw in raw.lower() or kw in raw for kw in kws):
                    stat_hits.append(skey)
            if not stat_hits and ("防、" in raw or "防，" in raw):
                stat_hits = ["def", "spd"]
            elif not stat_hits and re.search(r"的\s*防\s*[降提]", raw):
                stat_hits = ["def"]

            actor_name = None
            m_st_actor = re.match(r"^(?:[對对]手的|The opposing\s+)?(.+?)(?:的|'s)", raw, flags=re.IGNORECASE)
            if m_st_actor:
                p_ent, _ = self.db.match_pokemon(m_st_actor.group(1))
                if p_ent:
                    side = self._reconcile_actor_side(p_ent.zh_hant, side, raw)
                    actor_name = p_ent.zh_hant
            if actor_name is None:
                actor_name = self.session.opponent_active if side == "opponent" else self.session.player_active

            if actor_name and stat_hits:
                mon = self._ensure_pokemon(side, actor_name)
                eff_delta = delta * 2 if mon.ability == "單純" else delta
                for sk in stat_hits:
                    cur = mon.stat_stages.get(sk, 0)
                    mon.stat_stages[sk] = max(-6, min(6, cur + eff_delta))

            return self._add_event(
                OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side=side,  # type: ignore[arg-type]
                    event_type=EventType.STAT_CHANGE,
                    actor=actor_name,
                    detail=raw,
                    source=source,
                ),
                dedup_window_key=f"stat|{turn}|{side}|{actor_name or ''}|{','.join(stat_hits)}|{direction}",
            )

        # Pattern 10: Ability activation (Intimidate, weather/terrain setters, etc.)
        ability_map = {
            "威嚇": ("威嚇", "intimidate"),
            "威吓": ("威嚇", "intimidate"),
            "intimidate": ("威嚇", "intimidate"),
            "揚沙": ("揚沙", "sand"),
            "扬沙": ("揚沙", "sand"),
            "sand stream": ("揚沙", "sand"),
            "日照": ("日照", "sun"),
            "drought": ("日照", "sun"),
            "降雨": ("降雨", "rain"),
            "drizzle": ("降雨", "rain"),
            "降雪": ("降雪", "snow"),
            "snow warning": ("降雪", "snow"),
            "青草製造者": ("青草製造者", "grassy"),
            "青草制造者": ("青草製造者", "grassy"),
            "grassy surge": ("青草製造者", "grassy"),
            "電氣製造者": ("電氣製造者", "electric"),
            "电气制造者": ("電氣製造者", "electric"),
            "electric surge": ("電氣製造者", "electric"),
            "精神製造者": ("精神製造者", "psychic"),
            "精神制造者": ("精神製造者", "psychic"),
            "psychic surge": ("精神製造者", "psychic"),
            "薄霧製造者": ("薄霧製造者", "misty"),
            "薄雾制造者": ("薄霧製造者", "misty"),
            "misty surge": ("薄霧製造者", "misty"),
        }
        matched_ab = None
        low_raw = raw.lower()
        for kw, ab_info in ability_map.items():
            if kw in raw or kw in low_raw:
                matched_ab = ab_info
                break
        if matched_ab or "特性" in tag:
            ab_zh = matched_ab[0] if matched_ab else None
            ab_eff = matched_ab[1] if matched_ab else None
            actor_name = None
            m_ab_actor = re.match(r"^(?:[對对]手的|The opposing\s+)?(.+?)(?:的|發動|发动|'s)", raw, flags=re.IGNORECASE)
            if m_ab_actor:
                p_ent, _ = self.db.match_pokemon(m_ab_actor.group(1))
                if p_ent:
                    side = self._reconcile_actor_side(p_ent.zh_hant, side, raw)
                    actor_name = p_ent.zh_hant
            if not ab_zh:
                for cand_ab in ("威嚇", "揚沙", "青草製造者", "引火", "輕裝", "飄浮", "濕潤之聲", "中毒激升", "毅力"):
                    if cand_ab in norm:
                        ab_zh = cand_ab
                        break
            if actor_name and ab_zh:
                mon = self._ensure_pokemon(side, actor_name)
                mon.ability = ab_zh
            if ab_eff == "intimidate":
                opp_side = "opponent" if side == "player" else "player"
                opp_team = self.session.opponent_team if opp_side == "opponent" else self.session.player_team
                opp_acts = self.session.opponent_actives if opp_side == "opponent" else self.session.player_actives
                for aname in opp_acts:
                    if aname in opp_team:
                        tmon = opp_team[aname]
                        d = -2 if tmon.ability == "單純" else -1
                        tmon.stat_stages["atk"] = max(-6, min(6, tmon.stat_stages.get("atk", 0) + d))
            elif ab_eff in ("sun", "rain", "sand", "snow"):
                self.session.field.weather = {"sun": "大晴天", "rain": "下雨", "sand": "沙暴", "snow": "下雪"}[ab_eff]
            elif ab_eff in ("grassy", "electric", "psychic", "misty"):
                self.session.field.terrain = {
                    "grassy": "青草場地", "electric": "電氣場地", "psychic": "精神場地", "misty": "薄霧場地"
                }[ab_eff]
            if ab_zh:
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=side,  # type: ignore[arg-type]
                        event_type=EventType.ABILITY_REVEALED,
                        actor=actor_name,
                        ability=ab_zh,
                        detail=f"{actor_name or '?'} 特性：{ab_zh}",
                        source=source,
                    ),
                    dedup_window_key=f"ability|{turn}|{side}|{actor_name or ''}|{ab_zh}",
                )

        # Pattern 11: Field / Weather / Terrain / Tailwind / Trick Room / Screens
        field_changed = False
        is_end_msg = any(k in raw for k in ("恢復了正常", "恢复了正常", "消失了", "平息了", "停了", "減弱了", "减弱了", "結束了", "结束了", "ended", "wore off", "subsided"))
        if any(k in raw for k in ("大晴天", "陽光變強", "阳光变强", "sunlight turned harsh")):
            self.session.field.weather = None if is_end_msg else "大晴天"
            field_changed = True
        elif any(k in raw for k in ("開始下雨", "开始下雨", "雨停了", "started to rain")):
            self.session.field.weather = None if is_end_msg else "下雨"
            field_changed = True
        elif any(k in raw for k in ("颳起了沙暴", "刮起了沙暴", "沙暴平息", "sandstorm kicked up")):
            self.session.field.weather = None if is_end_msg else "沙暴"
            field_changed = True
        elif any(k in raw for k in ("開始下雪", "开始下雪", "雪停了", "started to snow")):
            self.session.field.weather = None if is_end_msg else "下雪"
            field_changed = True
        elif any(k in raw for k in ("青草場地", "青草场地", "grassy terrain")):
            self.session.field.terrain = None if is_end_msg else "青草場地"
            field_changed = True
        elif any(k in raw for k in ("電氣場地", "电气场地", "electric terrain")):
            self.session.field.terrain = None if is_end_msg else "電氣場地"
            field_changed = True
        elif any(k in raw for k in ("精神場地", "精神场地", "psychic terrain")):
            self.session.field.terrain = None if is_end_msg else "精神場地"
            field_changed = True
        elif any(k in raw for k in ("薄霧場地", "薄雾场地", "misty terrain")):
            self.session.field.terrain = None if is_end_msg else "薄霧場地"
            field_changed = True
        elif any(k in raw for k in ("戲法空間", "戏法空间", "trick room")):
            self.session.field.trick_room = not is_end_msg
            field_changed = True
        elif any(k in raw for k in ("順風", "顺风", "tailwind")):
            is_opp_f = side == "opponent" or any(k in raw for k in ("對手", "对手", "opposing"))
            if is_opp_f:
                self.session.field.opponent_tailwind = not is_end_msg
            else:
                self.session.field.player_tailwind = not is_end_msg
            field_changed = True
        elif any(k in raw for k in ("極光幕", "极光幕", "aurora veil")):
            is_opp_f = side == "opponent" or any(k in raw for k in ("對手", "对手", "opposing"))
            if is_opp_f:
                self.session.field.opponent_aurora_veil = not is_end_msg
            else:
                self.session.field.player_aurora_veil = not is_end_msg
            field_changed = True
        elif any(k in raw for k in ("反射壁", "reflect")):
            is_opp_f = side == "opponent" or any(k in raw for k in ("對手", "对手", "opposing"))
            if is_opp_f:
                self.session.field.opponent_reflect = not is_end_msg
            else:
                self.session.field.player_reflect = not is_end_msg
            field_changed = True
        elif any(k in raw for k in ("光牆", "光墙", "light screen")):
            is_opp_f = side == "opponent" or any(k in raw for k in ("對手", "对手", "opposing"))
            if is_opp_f:
                self.session.field.opponent_light_screen = not is_end_msg
            else:
                self.session.field.player_light_screen = not is_end_msg
            field_changed = True

        if field_changed:
            return self._add_event(
                OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side="neutral",
                    event_type=EventType.NOTE,
                    detail=f"場地變化：{raw}",
                    source=source,
                ),
                dedup_window_key=f"field|{turn}|{normalize_ocr_text(raw)[:16]}",
            )

        return False

    def record_manual_event(
        self,
        side: str,
        actor: str,
        move: str | None = None,
        item: str | None = None,
        ability: str | None = None,
        note: str | None = None,
    ) -> OperationEvent:
        """Allow quick manual logging/correction from the Web dashboard."""
        mon = self._set_active(side, actor)
        if item:
            mon.item = item
        if ability:
            mon.ability = ability
        if move:
            m_entry, _ = self.db.match_move(move)
            mname = m_entry.zh_hant if m_entry else move
            mon.record_move(mname, pp_max=m_entry.pp if m_entry else None, increment_used=True)
            ev = OperationEvent(
                turn=self.session.turn,
                timestamp_s=0.0,
                side=side,  # type: ignore[arg-type]
                event_type=EventType.MOVE_USED,
                actor=mon.name,
                move=mname,
                detail=note or f"[手動] {mon.name} 使出了 {mname}",
                source=EventSource.MANUAL,
            )
        else:
            ev = OperationEvent(
                turn=self.session.turn,
                timestamp_s=0.0,
                side=side,  # type: ignore[arg-type]
                event_type=EventType.NOTE,
                actor=mon.name,
                item=item,
                ability=ability,
                detail=note or f"[手動] 記錄 {mon.name}",
                source=EventSource.MANUAL,
            )
        self.session.events.append(ev)
        return ev
