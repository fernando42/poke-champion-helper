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
)
from poke_helper.vision.scene_classifier import SceneType

if TYPE_CHECKING:
    from poke_helper.vision.frame_parser import FrameObservation
    from poke_helper.vision.history_stitcher import HistoryLogEntry


class BattleTracker:
    """Consumes FrameObservations and maintains an accurate, deduplicated BattleSession."""

    def __init__(self, db: PokedexDB | None = None, session_id: str | None = None) -> None:
        self.db = db or get_pokedex_db()
        self.session = BattleSession(session_id=session_id or uuid.uuid4().hex[:12])
        self._last_subtitle_norm: str = ""
        self._last_subtitle_ts: float = -999.0
        self._recent_event_keys: set[str] = set()
        self._in_command_select: bool = False
        self._had_action_since_command: bool = False

    def reset(self, session_id: str | None = None) -> BattleSession:
        self.session = BattleSession(session_id=session_id or uuid.uuid4().hex[:12])
        self._last_subtitle_norm = ""
        self._last_subtitle_ts = -999.0
        self._recent_event_keys.clear()
        self._in_command_select = False
        self._had_action_since_command = False
        return self.session

    def finish(self) -> BattleSession:
        self.session.ended_at = datetime.now(timezone.utc).isoformat()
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
        for p in team.values():
            p.is_active = p.name == mon.name
        if side == "player":
            self.session.player_active = mon.name
        else:
            self.session.opponent_active = mon.name
        return mon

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

        # 1. Team Preview
        if obs.player_team_preview:
            names = []
            for pname, item_name in obs.player_team_preview:
                mon = self._ensure_pokemon("player", pname)
                if item_name and not mon.item:
                    mon.item = item_name
                names.append(mon.name)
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

        # 2. Turn boundary heuristic: returning to COMMAND_SELECT after battle actions increments turn
        if obs.scene == SceneType.COMMAND_SELECT:
            if not self._in_command_select and self._had_action_since_command:
                self.session.turn += 1
                self._had_action_since_command = False
            self._in_command_select = True
        elif obs.scene == SceneType.BATTLE_ACTION:
            self._in_command_select = False

        # 3. HUD active Pokémon & exact HP / PP tracking
        if obs.opponent_active_name:
            opp = self._set_active("opponent", obs.opponent_active_name)
            if obs.opponent_hp_pct is not None:
                prev_pct = opp.hp_pct
                opp.hp_pct = obs.opponent_hp_pct
                if prev_pct - obs.opponent_hp_pct >= 2.0:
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
        elif obs.opponent_hp_pct is not None and self.session.opponent_active:
            opp = self.session.opponent_team[self.session.opponent_active]
            opp.hp_pct = obs.opponent_hp_pct

        if obs.player_active_name:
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
                if self._parse_event_sentence(
                    text=obs.subtitle_text,
                    turn=self.session.turn,
                    timestamp_s=obs.timestamp_s,
                    hint_side=None,
                    tag="",
                    source=EventSource.LIVE,
                ):
                    self._had_action_since_command = True

        # 5. In-Battle History Modal Ground-Truth Reconciliation
        if obs.history_new_entries:
            self.reconcile_from_history(obs.history_new_entries, timestamp_s=obs.timestamp_s)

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

        is_opp_text = raw.startswith(("對手", "对手")) or "對手的" in raw or "对手的" in raw
        side = hint_side or ("opponent" if is_opp_text else "player")

        # Pattern 1: Exact numeric HP change from History Modal ("貓鼬斬 HP 167→7" / "HP167一7")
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

        # Pattern 2: Mega Evolution ("對手的暴飛龍超級進化成了 超級暴飛龍！" / mixed simp-trad "超级進化成了")
        m_mega = re.search(r"(?:[對对]手的)?(.+?)(?:超[級级][進进]化成了|超[級级][進进]化)\s*(.+)", raw)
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

        # Pattern 3: Move used ("對手的西獅海壬使出了 月亮之力！" / "烈咬陸鯊使出了 力量寶石！")
        m_move = re.search(r"(?:[對对]手的)?(.+?)使出了\s*(.+)", raw)
        if m_move:
            raw_actor, raw_move = m_move.group(1).strip(), m_move.group(2).strip("！!。 ")
            p_entry, _ = self.db.match_pokemon(raw_actor)
            m_entry, _ = self.db.match_move(raw_move)
            if p_entry or m_entry:
                actor_name = p_entry.zh_hant if p_entry else (
                    self.session.opponent_active if side == "opponent" else self.session.player_active
                )
                move_name = m_entry.zh_hant if m_entry else raw_move
                ev = OperationEvent(
                    turn=turn,
                    timestamp_s=timestamp_s,
                    side=side,  # type: ignore[arg-type]
                    event_type=EventType.MOVE_USED,
                    actor=actor_name,
                    move=move_name,
                    detail=f"{'對手' if side == 'opponent' else '我方'} {actor_name or '?'} 使出了 {move_name}",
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
                        mon.record_move(move_name, pp_max=m_entry.pp if m_entry else None, increment_used=True)
                return added

        # Pattern 4: Switch-in ("派出了 暴飛龍！" / "上吧！貓鼬斬！")
        m_send = re.search(r"(?:派出了|上吧[！!]?)\s*(.+)", raw)
        if m_send:
            p_entry, _ = self.db.match_pokemon(m_send.group(1))
            if p_entry:
                send_side = hint_side or ("player" if "上吧" in raw else "opponent")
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

        # Pattern 5: Faint ("對手的暴飛龍倒下了")
        m_faint = re.search(r"(?:[對对]手的)?(.+?)倒下了", raw)
        if m_faint:
            p_entry, _ = self.db.match_pokemon(m_faint.group(1))
            if p_entry:
                mon = self._ensure_pokemon(side, p_entry.zh_hant)
                mon.is_fainted = True
                mon.hp_pct = 0.0
                mon.hp_current = 0
                # Also mark Mega variant fainted if active/present
                team = self.session.player_team if side == "player" else self.session.opponent_team
                for other in team.values():
                    if other.dex_id is not None and other.dex_id == mon.dex_id:
                        other.is_fainted = True
                        other.hp_pct = 0.0
                        other.hp_current = 0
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

        # Pattern 7: Critical hit
        if "要害" in raw:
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
