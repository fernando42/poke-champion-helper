"""SQLite persistence and Markdown/JSON battle replay exporter."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from poke_helper.state.models import BattleSession


class BattleStorage:
    """Stores completed and in-progress BattleSessions in local SQLite."""

    def __init__(self, db_path: str | Path = "data/battles.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS battle_sessions (
                    session_id TEXT PRIMARY KEY,
                    format TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    turns INTEGER NOT NULL,
                    event_count INTEGER NOT NULL,
                    player_summary TEXT,
                    opponent_summary TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def save(self, session: BattleSession) -> None:
        player_summary = ", ".join(list(session.player_team.keys())[:6])
        opponent_summary = ", ".join(list(session.opponent_team.keys())[:6])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO battle_sessions (
                    session_id, format, started_at, ended_at, turns, event_count,
                    player_summary, opponent_summary, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    ended_at = excluded.ended_at,
                    turns = excluded.turns,
                    event_count = excluded.event_count,
                    player_summary = excluded.player_summary,
                    opponent_summary = excluded.opponent_summary,
                    payload_json = excluded.payload_json
                """,
                (
                    session.session_id,
                    session.format,
                    session.started_at,
                    session.ended_at,
                    session.turn,
                    len(session.events),
                    player_summary,
                    opponent_summary,
                    session.model_dump_json(),
                ),
            )

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, format, started_at, ended_at, turns, event_count,
                       player_summary, opponent_summary
                FROM battle_sessions
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> BattleSession | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM battle_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return BattleSession.model_validate_json(row["payload_json"])


def export_session_markdown(session: BattleSession) -> str:
    """Render a clean Markdown battle replay and opponent scouting summary."""
    lines = [
        f"# Pokémon Champions 對戰復盤 ({session.session_id})",
        "",
        f"- **規則**: {session.format}",
        f"- **開始時間**: {session.started_at}",
        f"- **總回合數**: {session.turn}",
        f"- **記錄事件數**: {len(session.events)}",
        "",
        "## 對手已暴露配置追蹤",
        "",
        "| 寶可夢 | 剩餘 HP | 已暴露招式 (已用PP) | 持有物 | 特性 | 狀態 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: |",
    ]
    for mon in session.opponent_team.values():
        moves_str = ", ".join(f"{m.name}({m.pp_used})" for m in mon.moves) or "—"
        hp_str = "倒下" if mon.is_fainted else f"{mon.hp_pct:.0f}%"
        lines.append(
            f"| {mon.name} | {hp_str} | {moves_str} | {mon.item or '—'} | {mon.ability or '—'} | {mon.status or '正常'} |"
        )

    lines.extend(["", "## 逐回合操作時間線", ""])
    ordered_events = [ev for _, ev in sorted(enumerate(session.events), key=lambda pair: (pair[1].turn, pair[0]))]
    current_turn = -1
    for ev in ordered_events:
        if ev.turn != current_turn:
            current_turn = ev.turn
            label = "選隊階段" if current_turn == 0 else f"回合 {current_turn}"
            lines.append(f"### {label}")
        badge = {"history_modal": "📋歷史校準", "manual": "✏️手動", "live": "🎥即時"}[ev.source.value]
        lines.append(f"- [{badge}] {ev.detail}")
    lines.append("")
    return "\n".join(lines)
