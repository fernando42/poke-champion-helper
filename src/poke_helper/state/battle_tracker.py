"""Turn-by-turn battle state machine with live subtitle debouncing and History Modal reconciliation."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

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

    def apply_user_team(self, team: UserTeam, override_format: bool = True) -> None:
        """Bind a user-configured UserTeam onto player_team, injecting exact Lv50 stats, nature, ability, item, and 4 moves."""
        self.bound_team_id = team.team_id
        if override_format and team.format in ("singles", "doubles"):
            self.session.format = team.format
            self._format_source = "team"
        for member in team.members:
            mon = self._ensure_pokemon("player", member.species)
            if member.item:
                mon.item = member.item
            if member.ability:
                mon.ability = member.ability
            if member.nature:
                mon.nature = member.nature
            if member.notes:
                mon.notes = member.notes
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
        if canonical not in team:
            team[canonical] = PokemonBattleState(
                name=canonical,
                dex_id=entry.dex_id if entry else None,
                form_id=entry.form_id if entry else 0,
                side=side,  # type: ignore[arg-type]
                is_mega="超級" in canonical,
            )
        return team[canonical]

    def _set_active(self, side: str, name: str) -> PokemonBattleState:
        team = self.session.player_team if side == "player" else self.session.opponent_team
        mon = self._ensure_pokemon(side, name)
        actives = self.session.player_actives if side == "player" else self.session.opponent_actives
        if self.session.format == "doubles":
            if mon.name not in actives:
                actives.append(mon.name)
                if len(actives) > 2:
                    actives.pop(0)
            for p in team.values():
                p.is_active = p.name in actives
        else:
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
        mons = [self._ensure_pokemon(side, n) for n in names if n]
        canonical_names = []
        for m in mons:
            if m.name not in canonical_names:
                canonical_names.append(m.name)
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
            self._set_actives_list("opponent", [s.name for s in obs.opponent_active_slots if s.name])
            for slot in obs.opponent_active_slots:
                if not slot.name:
                    continue
                opp = self._ensure_pokemon("opponent", slot.name)
                if slot.hp_pct is not None and (slot.hp_is_exact or opp.hp_pct == 100.0):
                    prev_pct = opp.hp_pct
                    opp.hp_pct = slot.hp_pct
                    if slot.hp_is_exact and prev_pct - slot.hp_pct >= 2.0:
                        self._add_event(
                            OperationEvent(
                                turn=self.session.turn,
                                timestamp_s=obs.timestamp_s,
                                side="opponent",
                                event_type=EventType.HP_CHANGE,
                                actor=opp.name,
                                hp_pct_before=prev_pct,
                                hp_pct_after=slot.hp_pct,
                                detail=f"對手 {opp.name} HP {prev_pct:.0f}% → {slot.hp_pct:.0f}%",
                                source=EventSource.LIVE,
                            )
                        )
        elif obs.opponent_active_name:
            opp = self._set_active("opponent", obs.opponent_active_name)
            if obs.opponent_hp_pct is not None and (obs.opponent_hp_is_exact or opp.hp_pct == 100.0):
                prev_pct = opp.hp_pct
                opp.hp_pct = obs.opponent_hp_pct
                if obs.opponent_hp_is_exact and prev_pct - obs.opponent_hp_pct >= 2.0:
                    self._add_event(
                        OperationEvent(
                            turn=self.session.turn,
                            timestamp_s=obs.timestamp_s,
                            side="opponent",
                            event_type=EventType.HP_CHANGE,
                            actor=opp.name,
                            hp_pct_before=prev_pct,
                            hp_pct_after=obs.opponent_hp_pct,
                            detail=f"對手 {opp.name} HP {prev_pct:.0f}% → {obs.opponent_hp_pct:.0f}%",
                            source=EventSource.LIVE,
                        )
                    )
        elif obs.opponent_hp_pct is not None and obs.opponent_hp_is_exact and self.session.opponent_active:
            opp = self.session.opponent_team[self.session.opponent_active]
            opp.hp_pct = obs.opponent_hp_pct

        if obs.player_active_slots:
            self._set_actives_list("player", [s.name for s in obs.player_active_slots if s.name])
            cmd_owner: PokemonBattleState | None = None
            for slot in obs.player_active_slots:
                if not slot.name:
                    continue
                pl = self._ensure_pokemon("player", slot.name)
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
                elif slot.hp_pct is not None:
                    pl.hp_pct = slot.hp_pct
            if cmd_owner is None and obs.player_active_slots and obs.player_active_slots[0].name:
                cmd_owner = self._ensure_pokemon("player", obs.player_active_slots[0].name)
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
            pl = self._set_active("player", obs.player_active_name)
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
            elif obs.player_hp_pct is not None:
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
            if norm != self._last_subtitle_norm or (obs.timestamp_s - self._last_subtitle_ts) > 4.0:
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

        # Pattern 2: Mega Evolution (zh-Hant / zh-Hans / en / ja / ko)
        m_mega = (
            re.search(r"(?:[對对]手的)?(.+?)(?:超[級级][進进]化成了|超[級级][進进]化)\s*(.+)", raw)
            or re.search(r"(?:The opposing\s+)?(.+?)\s+has Mega Evolved into\s+(.+)", raw, flags=re.IGNORECASE)
            or re.search(r"(?:相手の)?(.+?)は\s*(.+?)にメガシンカした", raw)
            or re.search(r"(?:상대\s+)?(.+?)(?:은|는)\s+(.+?)(?:으로|로)\s*메가진화했다", raw)
        )
        if m_mega:
            mega_entry, _ = self.db.match_pokemon(m_mega.group(2))
            base_entry, _ = self.db.match_pokemon(m_mega.group(1))
            mega_name = mega_entry.zh_hant if mega_entry else (
                f"超級{base_entry.zh_hant}" if base_entry else m_mega.group(2).strip("！! ")
            )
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
                )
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

        # Pattern 6: Held item revealed ("貓鼬斬使用了 劇毒寶珠！" / "因劇毒寶珠而中毒了")
        m_item_use = re.search(r"(?:[對对]手的)?(.+?)(?:使用了|因)\s*(.+?)(?:[！!]|而|$)", raw)
        if m_item_use and ("持有物" in tag or "寶珠" in norm or "果" in norm or "東西" in norm or "披帶" in norm):
            i_entry, _ = self.db.match_item(m_item_use.group(2))
            if i_entry:
                p_entry, _ = self.db.match_pokemon(m_item_use.group(1))
                actor_name = p_entry.zh_hant if p_entry else (
                    self.session.opponent_active if side == "opponent" else self.session.player_active
                )
                if actor_name:
                    mon = self._ensure_pokemon(side, actor_name)
                    mon.item = i_entry.zh_hant
                return self._add_event(
                    OperationEvent(
                        turn=turn,
                        timestamp_s=timestamp_s,
                        side=side,  # type: ignore[arg-type]
                        event_type=EventType.ITEM_REVEALED,
                        actor=actor_name,
                        item=i_entry.zh_hant,
                        detail=f"{actor_name or '?'} 觸發持有物：{i_entry.zh_hant}",
                        source=source,
                    ),
                    dedup_window_key=f"item|{turn}|{side}|{actor_name or ''}|{i_entry.zh_hant}",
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

        # Pattern 9: Stat changes
        if any(k in raw for k in ("降低了", "提高了", "大幅降低", "大幅提高")):
            direction = "降低" if "降低" in raw else "提高"
            return self._add_event(
                OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side=side,  # type: ignore[arg-type]
                    event_type=EventType.STAT_CHANGE,
                    detail=raw,
                    source=source,
                ),
                dedup_window_key=f"stat|{turn}|{side}|{direction}",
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
