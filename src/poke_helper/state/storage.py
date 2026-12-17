"""SQLite persistence and Markdown/JSON battle replay exporter."""

from __future__ import annotations

import json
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
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_traces (
                    trace_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    format TEXT NOT NULL,
                    turn INTEGER NOT NULL,
                    phase TEXT NOT NULL,
                    scene TEXT NOT NULL,
                    trigger_source TEXT NOT NULL,
                    lang TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    elapsed_ms REAL NOT NULL,
                    rounds_count INTEGER NOT NULL,
                    tool_calls_count INTEGER NOT NULL,
                    has_thoughts INTEGER NOT NULL,
                    has_frame INTEGER NOT NULL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    player_actives_summary TEXT,
                    opponent_actives_summary TEXT,
                    final_advice TEXT,
                    error TEXT,
                    payload_json TEXT NOT NULL,
                    frame_jpeg BLOB
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_traces_created ON llm_traces (created_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_traces_session ON llm_traces (session_id, created_at DESC)")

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

    def save_llm_trace(self, trace: dict[str, Any], frame_jpeg: bytes | None = None) -> None:
        snap = trace.get("battle_snapshot") or {}
        usage = trace.get("usage_total") or {}
        my_active = snap.get("my_active") or []
        opp_active = snap.get("opponent_active") or []
        player_actives_summary = " / ".join(
            str(m.get("name", "?")) for m in my_active if isinstance(m, dict)
        )
        opponent_actives_summary = " / ".join(
            str(m.get("name", "?")) for m in opp_active if isinstance(m, dict)
        )
        payload_json = json.dumps(trace, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_traces (
                    trace_id, created_at, session_id, format, turn, phase, scene,
                    trigger_source, lang, model, status, elapsed_ms,
                    rounds_count, tool_calls_count, has_thoughts, has_frame,
                    prompt_tokens, completion_tokens, total_tokens,
                    player_actives_summary, opponent_actives_summary,
                    final_advice, error, payload_json, frame_jpeg
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    status = excluded.status,
                    elapsed_ms = excluded.elapsed_ms,
                    rounds_count = excluded.rounds_count,
                    tool_calls_count = excluded.tool_calls_count,
                    has_thoughts = excluded.has_thoughts,
                    has_frame = excluded.has_frame,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    total_tokens = excluded.total_tokens,
                    player_actives_summary = excluded.player_actives_summary,
                    opponent_actives_summary = excluded.opponent_actives_summary,
                    final_advice = excluded.final_advice,
                    error = excluded.error,
                    payload_json = excluded.payload_json,
                    frame_jpeg = COALESCE(excluded.frame_jpeg, llm_traces.frame_jpeg)
                """,
                (
                    str(trace.get("trace_id") or ""),
                    str(trace.get("created_at") or ""),
                    str(trace.get("session_id") or snap.get("session_id") or "empty"),
                    str(trace.get("format") or snap.get("format") or "singles"),
                    int(trace.get("turn") or 0),
                    str(trace.get("phase") or "command"),
                    str(trace.get("scene") or snap.get("scene") or ""),
                    str(trace.get("trigger_source") or "manual"),
                    str(trace.get("lang") or "zh-Hant"),
                    str(trace.get("model") or ""),
                    str(trace.get("status") or ("error" if trace.get("error") else "ok")),
                    float(trace.get("elapsed_ms") or 0.0),
                    len(trace.get("rounds") or []),
                    len(trace.get("tool_calls_used") or []),
                    1 if (trace.get("thoughts") or "").strip() else 0,
                    1 if frame_jpeg else 0,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                    usage.get("total_tokens"),
                    player_actives_summary,
                    opponent_actives_summary,
                    str(trace.get("final_advice") or ""),
                    trace.get("error"),
                    payload_json,
                    sqlite3.Binary(frame_jpeg) if frame_jpeg else None,
                ),
            )

    def list_llm_traces(
        self,
        *,
        session_id: str | None = None,
        status: str | None = None,
        query: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if status in ("ok", "error"):
            clauses.append("status = ?")
            params.append(status)
        if query and query.strip():
            like = f"%{query.strip()}%"
            clauses.append(
                "(model LIKE ? OR final_advice LIKE ? OR error LIKE ? "
                "OR player_actives_summary LIKE ? OR opponent_actives_summary LIKE ? OR payload_json LIKE ?)"
            )
            params.extend([like, like, like, like, like, like])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(500, int(limit)))
        off = max(0, int(offset))
        with self._connect() as conn:
            total_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM llm_traces {where_sql}", params).fetchone()
            rows = conn.execute(
                f"""
                SELECT trace_id, created_at, session_id, format, turn, phase, scene,
                       trigger_source, lang, model, status, elapsed_ms,
                       rounds_count, tool_calls_count, has_thoughts, has_frame,
                       prompt_tokens, completion_tokens, total_tokens,
                       player_actives_summary, opponent_actives_summary,
                       final_advice, error
                FROM llm_traces
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                params + [lim, off],
            ).fetchall()
            sess_rows = conn.execute(
                """
                SELECT session_id, COUNT(*) AS count, MAX(created_at) AS latest_at
                FROM llm_traces
                GROUP BY session_id
                ORDER BY latest_at DESC
                LIMIT 50
                """
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["has_thoughts"] = bool(d["has_thoughts"])
            d["has_frame"] = bool(d["has_frame"])
            items.append(d)
        return {
            "total": int(total_row["cnt"]) if total_row else 0,
            "traces": items,
            "sessions": [dict(sr) for sr in sess_rows],
        }

    def get_llm_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, has_frame FROM llm_traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["payload_json"])
        data["has_frame"] = bool(row["has_frame"])
        return data

    def get_llm_trace_frame(self, trace_id: str) -> bytes | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT frame_jpeg FROM llm_traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
        if row is None or row["frame_jpeg"] is None:
            return None
        return bytes(row["frame_jpeg"])

    def delete_llm_trace(self, trace_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM llm_traces WHERE trace_id = ?", (trace_id,))
        return cur.rowcount > 0

    def clear_llm_traces(self, session_id: str | None = None) -> int:
        with self._connect() as conn:
            if session_id:
                cur = conn.execute("DELETE FROM llm_traces WHERE session_id = ?", (session_id,))
            else:
                cur = conn.execute("DELETE FROM llm_traces")
        return cur.rowcount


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


def _fmt_field_summary(field: dict[str, Any]) -> str:
    parts: list[str] = []
    if field.get("weather"):
        parts.append(f"天气={field['weather']}({field.get('weather_turns') or '?'})")
    if field.get("terrain"):
        parts.append(f"场地={field['terrain']}({field.get('terrain_turns') or '?'})")
    if field.get("trick_room"):
        parts.append("戏法空间")
    if field.get("player_tailwind"):
        parts.append("我方顺风")
    if field.get("opponent_tailwind"):
        parts.append("对手顺风")
    return " / ".join(parts) if parts else "无特殊场地效果"


def export_llm_trace_markdown(trace: dict[str, Any]) -> str:
    """Render a detailed Markdown debug report combining battlefield state, inputs, thoughts, tools, and output."""
    snap = trace.get("battle_snapshot") or {}
    req = trace.get("request") or {}
    usage = trace.get("usage_total") or {}
    lines = [
        f"# AI 交互调试日志 ({trace.get('trace_id', '')})",
        "",
        f"- **时间**: {trace.get('created_at', '')}",
        f"- **对局 ID**: {trace.get('session_id', '')}",
        f"- **赛制 / 回合 / 阶段 / 场景**: {trace.get('format', '')} / T{trace.get('turn', '')} / {trace.get('phase', '')} / {trace.get('scene', '')}",
        f"- **触发方式 / 语言**: {trace.get('trigger_source', '')} / {trace.get('lang', '')}",
        f"- **模型 / 状态 / 耗时**: `{trace.get('model', '')}` / `{trace.get('status', '')}` / {trace.get('elapsed_ms', 0)} ms",
        (
            f"- **Token 消耗**: prompt={usage.get('prompt_tokens', '—')}, "
            f"completion={usage.get('completion_tokens', '—')}, total={usage.get('total_tokens', '—')}"
        ),
        "",
        "## 1. 场上实际情况 (Battlefield Snapshot)",
        "",
        f"- **场地状态**: {_fmt_field_summary(snap.get('field') or {})}",
        f"- **当前选招精灵**: {snap.get('selecting_pokemon') or '—'}",
        "",
        "### 我方阵营",
    ]
    for m in snap.get("my_active") or []:
        mvs = ", ".join(
            f"{mv.get('name')}({mv.get('pp_current', '?')}/{mv.get('pp_max', '?')})"
            if isinstance(mv, dict) else str(mv)
            for mv in (m.get("moves") or [])
        )
        spe = (m.get("exact_stats") or {}).get("spe", "?")
        lines.append(
            f"- [场上] **{m.get('name', '?')}** HP={m.get('hp', '?')} | 道具={m.get('item') or '—'} | "
            f"特性={m.get('ability') or '—'} | 速={spe} | 招式=[{mvs}]"
        )
    for m in snap.get("my_bench") or []:
        mvs = ", ".join(mv.get("name", str(mv)) if isinstance(mv, dict) else str(mv) for mv in (m.get("moves") or []))
        spe = (m.get("exact_stats") or {}).get("spe", "?")
        lines.append(
            f"- [后排] {m.get('name', '?')} HP={m.get('hp', '?')} | 道具={m.get('item') or '—'} | "
            f"特性={m.get('ability') or '—'} | 速={spe} | 招式=[{mvs}]"
        )
    if not (snap.get("my_active") or snap.get("my_bench")):
        lines.append("- （无我方精灵信息）")

    lines.extend(["", "### 对手阵营"])
    for m in snap.get("opponent_active") or []:
        mvs = ", ".join(
            f"{mv.get('name')}(用{mv.get('pp_used', 0)})" if isinstance(mv, dict) else str(mv)
            for mv in (m.get("revealed_moves") or [])
        )
        pred = ", ".join(
            f"{p.get('name')}({p.get('usage_pct')}%)" for p in (m.get("pdetail_predicted_unrevealed_moves") or [])[:4]
        )
        lines.append(
            f"- [场上] **{m.get('name', '?')}** HP={m.get('hp_pct', '?')}% | 道具={m.get('revealed_item') or '未知'} | "
            f"特性={m.get('revealed_ability') or '未知'} | 已暴露=[{mvs or '无'}]"
            + (f" | 赛季高频未暴露=[{pred}]" if pred else "")
        )
    for m in snap.get("opponent_bench") or []:
        mvs = ", ".join(str(x) for x in (m.get("revealed_moves") or []))
        hp_label = "(已倒下)" if m.get("fainted") else f"HP={m.get('hp_pct', '?')}%"
        lines.append(
            f"- [后排] {m.get('name', '?')} {hp_label} | "
            f"道具={m.get('revealed_item') or '未知'} | 已暴露=[{mvs or '无'}]"
        )
    if not (snap.get("opponent_active") or snap.get("opponent_bench")):
        lines.append("- （无对手精灵信息）")

    recent_events = snap.get("recent_events") or []
    if recent_events:
        lines.extend(["", "### 最近场上事件"])
        for ev in recent_events:
            lines.append(f"- [T{ev.get('turn', '?')}] {ev.get('detail', '')}")

    lines.extend([
        "",
        "## 2. 最终输出 (Final Output)",
        "",
        f"- **Final Advice**: {trace.get('final_advice') or '（空）'}",
    ])
    if trace.get("error"):
        lines.append(f"- **Error**: `{trace['error']}`")
    lines.extend([
        "",
        "**模型原始最终文本 (`raw_final_content`)**:",
        "```text",
        str(trace.get("raw_final_content") or "(empty)"),
        "```",
        "",
        "## 3. 逐轮思考与 MCP 工具交互 (Rounds)",
        "",
    ])

    for rnd in trace.get("rounds") or []:
        r_num = rnd.get("round", "?")
        u = rnd.get("usage") or {}
        lines.append(
            f"### Round {r_num} (HTTP {rnd.get('http_status', '?')}, {rnd.get('elapsed_ms', 0)} ms, "
            f"finish={rnd.get('finish_reason') or '—'}, tokens={u.get('total_tokens', '—')})"
        )
        if rnd.get("fallback_triggered"):
            lines.append(f"- **触发降级**: {rnd.get('error_body') or '400 fallback to toolless'}")
        if rnd.get("assistant_thought"):
            lines.extend(["- **模型思考**:", "```text", str(rnd["assistant_thought"]), "```"])
        for tc in rnd.get("tool_calls") or []:
            trunc_note = " ⚠️已截断" if tc.get("truncated") else ""
            lines.append(
                f"- **工具 `{tc.get('tool')}`** ({tc.get('elapsed_ms', 0)} ms, "
                f"{tc.get('sent_chars', 0)}/{tc.get('result_chars', 0)} chars{trunc_note})"
            )
            lines.extend([
                "  参数:",
                "  ```json",
                json.dumps(tc.get("args") or {}, ensure_ascii=False, indent=2),
                "  ```",
                "  返回给模型的内容:",
                "  ```json",
                str(tc.get("sent_content") or json.dumps(tc.get("result"), ensure_ascii=False, indent=2)),
                "  ```",
            ])
        if rnd.get("assistant_raw_content"):
            lines.extend(["- **本轮原始输出**:", "```text", str(rnd["assistant_raw_content"]), "```"])
        lines.append("")

    lines.extend([
        "## 4. 完整输入 (Inputs)",
        "",
        f"- **Endpoint**: `{req.get('endpoint', '')}` | **Tools 模式**: `{'降级无 Tools' if req.get('fallback_toolless') else 'Function Calling'}`",
        f"- **参数**: temp={req.get('temperature')}, max_tokens={req.get('max_tokens')}, context_length={req.get('context_length')}, max_tool_rounds={req.get('max_tool_rounds')}",
        "",
        "### User Prompt",
        "```text",
        str(req.get("user_prompt") or ""),
        "```",
        "",
        "### System Prompt",
        "```text",
        str(req.get("system_prompt") or ""),
        "```",
        "",
    ])
    return "\n".join(lines)
