"""Configurable OpenAI-compatible real-time AI Battle Coach invoking MCP tools."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel

from poke_helper.config import env_bool, env_float, env_int, env_optional_str, load_project_env
from poke_helper.mcp_server import ToolContext, dispatch_mcp_tool, get_openai_tool_schemas

logger = logging.getLogger("poke_helper.llm_coach")


class LLMConfig(BaseModel):
    """User-configurable OpenAI-compatible LLM endpoint (persisted locally, gitignored)."""

    enabled: bool = False
    auto_advise_realtime: bool = True
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.2
    timeout_s: float = 25.0
    max_tool_rounds: int = 3
    context_length: int = 16384
    max_tokens: int = 1024
    log_thoughts_path: str = "data/llm_coach.log"
    extra_system_prompt: str = ""

    def masked_dict(self) -> dict[str, Any]:
        d = self.model_dump()
        key = d.get("api_key", "")
        d["has_api_key"] = bool(key)
        d["api_key"] = (key[:4] + "****" + key[-2:]) if len(key) >= 8 else ("****" if key else "")
        return d


@dataclass
class CoachAdvice:
    turn: int
    phase: str
    text: str
    model: str
    elapsed_ms: float
    tool_calls_used: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    trace_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "phase": self.phase,
            "text": self.text,
            "model": self.model,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "tool_calls_used": self.tool_calls_used,
            "error": self.error,
            "trace_id": self.trace_id,
        }


def default_llm_config_path() -> Path:
    cwd_p = Path.cwd() / "configs" / "llm_config.local.yaml"
    if cwd_p.parent.exists():
        return cwd_p
    return Path(__file__).resolve().parents[3] / "configs" / "llm_config.local.yaml"


class OpenAIMcpCoach:
    """Real-time Pokémon Champions coach backed by an OpenAI-compatible model and MCP tools."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        load_project_env()
        self.config_path = Path(config_path) if config_path else default_llm_config_path()
        self.config = self._load_config()
        self._http_client = http_client

    def _load_config(self) -> LLMConfig:
        merged = LLMConfig().model_dump()

        # Layer 2: POKE_HELPER_LLM_* environment variables
        if env_optional_str("POKE_HELPER_LLM_ENABLED") is not None:
            merged["enabled"] = env_bool("POKE_HELPER_LLM_ENABLED", bool(merged["enabled"]))
        if env_optional_str("POKE_HELPER_LLM_AUTO_REALTIME") is not None:
            merged["auto_advise_realtime"] = env_bool(
                "POKE_HELPER_LLM_AUTO_REALTIME", bool(merged["auto_advise_realtime"])
            )
        if (v := env_optional_str("POKE_HELPER_LLM_BASE_URL")) is not None:
            merged["base_url"] = v
        if (v := env_optional_str("POKE_HELPER_LLM_API_KEY")) is not None:
            merged["api_key"] = v
        if (v := env_optional_str("POKE_HELPER_LLM_MODEL")) is not None:
            merged["model"] = v
        if env_optional_str("POKE_HELPER_LLM_TEMPERATURE") is not None:
            merged["temperature"] = env_float("POKE_HELPER_LLM_TEMPERATURE", float(merged["temperature"]))
        if env_optional_str("POKE_HELPER_LLM_TIMEOUT_S") is not None:
            merged["timeout_s"] = env_float("POKE_HELPER_LLM_TIMEOUT_S", float(merged["timeout_s"]))
        if env_optional_str("POKE_HELPER_LLM_MAX_TOOL_ROUNDS") is not None:
            merged["max_tool_rounds"] = env_int("POKE_HELPER_LLM_MAX_TOOL_ROUNDS", int(merged["max_tool_rounds"]))
        if env_optional_str("POKE_HELPER_LLM_CONTEXT_LENGTH") is not None:
            merged["context_length"] = env_int("POKE_HELPER_LLM_CONTEXT_LENGTH", int(merged["context_length"]))
        if env_optional_str("POKE_HELPER_LLM_MAX_TOKENS") is not None:
            merged["max_tokens"] = env_int("POKE_HELPER_LLM_MAX_TOKENS", int(merged["max_tokens"]))
        if (v := env_optional_str("POKE_HELPER_LLM_LOG_PATH")) is not None:
            merged["log_thoughts_path"] = v
        if (v := env_optional_str("POKE_HELPER_LLM_EXTRA_SYSTEM_PROMPT")) is not None:
            merged["extra_system_prompt"] = v

        # Layer 3: Local YAML file overrides env (except empty api_key keeps env key)
        if self.config_path.exists():
            try:
                raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
                for k, v in raw.items():
                    if k not in merged:
                        continue
                    if k == "api_key" and (v is None or v == ""):
                        continue
                    merged[k] = v
            except Exception:
                pass

        try:
            return LLMConfig.model_validate(merged)
        except Exception:
            return LLMConfig()

    def save_config(self, payload: dict[str, Any]) -> LLMConfig:
        # Preserve existing api_key if caller sends masked placeholder or empty string when key already exists
        merged = self.config.model_dump()
        for k, v in payload.items():
            if k == "api_key":
                if v is None or v == "" or "****" in str(v):
                    continue
            if k in merged:
                merged[k] = v
        self.config = LLMConfig.model_validate(merged)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            yaml.safe_dump(self.config.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return self.config

    @staticmethod
    def _system_prompt(lang: str, extra: str = "", battle_format: str = "singles") -> str:
        lang_hint = {
            "zh-Hant": "請務必使用「繁體中文」及寶可夢官方繁中譯名輸出最後一句話。",
            "zh-Hans": "请务必使用「简体中文」及宝可梦官方简中译名输出最后一句话。",
            "en": "Respond with ONE concise English sentence using official Pokémon names.",
            "ja": "日本語と公式ポケモン用語で、最後の一文のみを簡潔に出力してください。",
            "ko": "한국어와 공식 포켓몬 명칭으로 마지막 한 문장만 간결하게 출력하세요.",
        }.get(lang, "請用繁體中文輸出一句簡短操作建議。")
        if battle_format == "doubles":
            goal_rule = (
                "1. BATTLE OBJECTIVE (對戰目標): Win the 4v4 Doubles match by knocking out all 4 opponent battle Pokémon "
                "(2v2 active on field), prioritizing high-value KOs, speed control, Protect reads, and safe endgame positioning."
            )
            format_rule = (
                "2. FORMAT LOCK = DOUBLES (4v4, 2v2 on field): Always follow `battle.format`. Coordinate BOTH "
                "Left and Right active Pokémon (move + target, or switch-in)."
            )
            output_example = "「建議左側班基拉斯岩崩壓雙、右側烈咬陸鯊守住試探威脅。」"
        else:
            goal_rule = (
                "1. BATTLE OBJECTIVE (對戰目標): Win the 3v3 Singles match by knocking out all 3 opponent battle Pokémon "
                "(1v1 active on field), preserving key win conditions and forcing favorable trades."
            )
            format_rule = (
                "2. FORMAT LOCK = SINGLES (3v3, 1v1 on field): Always follow `battle.format`. NEVER invent Left/Right "
                "partner commands or Doubles 2v2 targeting; only 1 active Pokémon acts on each side."
            )
            output_example = "「建議烈咬陸鯊直接使出大地之力擊殺對手（若防圍巾則換入熾焰咆哮虎聯防）。」"

        base = (
            "You are a Master-tier Pokémon Champions competitive battle coach.\n"
            f"{goal_rule}\n"
            f"{format_rule}\n"
            "3. CORE GAME RULES (核心簡則): Lv50 format; higher move priority moves before speed; Doubles spread moves deal 0.75x damage; "
            "NEVER compute stats, speeds, or damage mentally — ALWAYS delegate exact math to the MCP tools below.\n"
            "4. TOOL-ROUTING PLAYBOOK (做什麼事就調用對應 MCP 工具):\n"
            "   - Inspect full live battlefield, my active/bench, opponent revealed info, pre-computed damage_matrix, speed_board, & pdetail predictions -> call `get_tactical_context` FIRST.\n"
            "   - Compute exact damage or KO% for a specific move, bench switch-in counterattack, stat stages (-1 Intimidate / +2 boost), weather/terrain/screens/burn, or chipped target HP -> call `calculate_damage_tool` (it auto-reads your live team stats/items and active weather/terrain).\n"
            "   - Check who moves first (including bench switch-ins, Choice Scarf, Tailwind, Paralysis, Trick Room, or speed stages) -> call `compare_speeds`.\n"
            "   - Look up any Pokémon's type weaknesses, base stats, and Season pdetail common builds -> call `lookup_pokemon`.\n"
            "   - Check move priority (+1/+2/-4), power, or Doubles spread target scope -> call `lookup_move`.\n"
            "   - Reverse-infer an opponent's item/EV spread from observed HP damage -> call `infer_opponent_build`.\n"
            "5. STRICT ONE-SENTENCE FINAL OUTPUT (最終輸出必須是一句話):\n"
            "   - Do NOT print your internal chain-of-thought, bullet lists, tables, or calculation breakdowns in the final message (thoughts are automatically saved to `data/llm_coach.log`).\n"
            f"   - Output ONLY ONE concise, direct tactical sentence telling the player what to do this turn (e.g. {output_example}).\n"
            f"   - {lang_hint}"
        )
        if extra.strip():
            base += f"\nUser extra preference:\n{extra.strip()}"
        return base

    @staticmethod
    def _capture_battle_snapshot(
        tool_ctx: ToolContext,
        lang: str,
        battle_format: str,
        turn: int,
        phase: str,
        scene: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Capture structured live battlefield state alongside the LLM interaction for debugging."""
        try:
            from poke_helper.assistant.tactical_context import build_tactical_context
            from poke_helper.mcp_server import _load_live_session_and_advice

            sess, advice = _load_live_session_and_advice(tool_ctx, lang=lang)
            active_team = tool_ctx.team_store.get_active_team()
            tactical = build_tactical_context(sess, advice, active_team, tool_ctx.db, lang=lang)
            resolved_scene = scene or (
                getattr(tool_ctx.pipeline, "_last_scene", None) if tool_ctx.pipeline is not None else None
            ) or phase
            ocr_metrics = (
                tool_ctx.pipeline.parser.metrics.to_dict()
                if tool_ctx.pipeline is not None and getattr(tool_ctx.pipeline, "parser", None) is not None
                else {}
            )
            snapshot = {
                "session_id": sess.session_id,
                "format": battle_format,
                "turn": turn,
                "phase": phase,
                "scene": resolved_scene,
                "selecting_pokemon": sess.selecting_pokemon,
                "field": sess.field.model_dump(),
                "my_active": tactical.get("my_active") or [],
                "my_bench": tactical.get("my_bench") or [],
                "opponent_active": tactical.get("opponent_active") or [],
                "opponent_bench": tactical.get("opponent_seen_bench") or [],
                "speed_board": tactical.get("speed_board") or [],
                "speed_proofs": tactical.get("speed_proofs") or [],
                "damage_matrix": tactical.get("damage_matrix") or [],
                "recent_events": [ev.model_dump() for ev in sess.events[-15:]],
                "ocr_metrics": ocr_metrics,
            }
            return sess.session_id, tactical, snapshot
        except Exception:
            return (
                "unknown",
                {},
                {
                    "session_id": "unknown",
                    "format": battle_format,
                    "turn": turn,
                    "phase": phase,
                    "scene": scene or phase,
                    "field": {},
                    "my_active": [],
                    "my_bench": [],
                    "opponent_active": [],
                    "opponent_bench": [],
                    "speed_board": [],
                    "speed_proofs": [],
                    "damage_matrix": [],
                    "recent_events": [],
                    "ocr_metrics": {},
                },
            )

    @staticmethod
    def _format_roster_summary(
        tool_ctx: ToolContext,
        lang: str,
        tactical: dict[str, Any] | None = None,
    ) -> str:
        """Build a concise roster summary of player & opponent Pokémon for the initial prompt."""
        if tactical is None:
            try:
                tactical = dispatch_mcp_tool("get_tactical_context", {"lang": lang}, ctx=tool_ctx)
            except Exception:
                return ""
        my_active = tactical.get("my_active") or []
        my_bench = tactical.get("my_bench") or []
        opp_active = tactical.get("opponent_active") or []
        opp_bench = tactical.get("opponent_seen_bench") or []

        def _fmt_my(mon: dict[str, Any]) -> str:
            mvs = "/".join(
                (m.get("name", str(m)) if isinstance(m, dict) else str(m))
                for m in (mon.get("moves") or [])[:4]
            )
            extras = [x for x in (mon.get("item"), mon.get("ability")) if x]
            spe = (mon.get("exact_stats") or {}).get("spe")
            if spe:
                extras.append(f"速{spe}")
            extra_str = f"[{', '.join(extras)}]" if extras else ""
            return f"{mon.get('name', '?')}({mon.get('hp', '?')}){extra_str}" + (f" 招式:{mvs}" if mvs else "")

        def _fmt_opp(mon: dict[str, Any]) -> str:
            mvs = "/".join(
                (m.get("name", str(m)) if isinstance(m, dict) else str(m))
                for m in (mon.get("revealed_moves") or [])[:4]
            )
            extras = [x for x in (mon.get("revealed_item"), mon.get("revealed_ability")) if x]
            extra_str = f"[{', '.join(extras)}]" if extras else ""
            hp = mon.get("hp_pct")
            hp_str = f"{hp}%" if hp is not None else "?"
            return f"{mon.get('name', '?')}({hp_str}){extra_str}" + (f" 已暴露:{mvs}" if mvs else "")

        my_parts = [_fmt_my(m) for m in my_active] + [f"後排:{_fmt_my(m)}" for m in my_bench]
        opp_parts = [_fmt_opp(m) for m in opp_active] + [
            f"後排:{_fmt_opp(m)}" + ("(倒)" if m.get("fainted") else "") for m in opp_bench
        ]
        lines = [
            f"- 我方精靈：{'；'.join(my_parts) if my_parts else '（尚未錄入或上場）'}",
            f"- 對手精靈：{'；'.join(opp_parts) if opp_parts else '（尚未出現）'}",
        ]
        return "\n".join(lines)

    @staticmethod
    def _trim_for_context(text: str, budget_chars: int) -> str:
        if len(text) <= budget_chars:
            return text
        marker = "...(已依 context_length 截斷)"
        keep = max(200, budget_chars - len(marker))
        return text[:keep] + marker

    @staticmethod
    def _extract_thought_and_clean_advice(msg: dict[str, Any]) -> tuple[str, str]:
        """Separate reasoning traces (<think> / reasoning_content) from final one-sentence advice."""
        raw_content = str(msg.get("content") or "")
        thoughts: list[str] = []
        for k in ("reasoning_content", "reasoning"):
            val = msg.get(k)
            if isinstance(val, str) and val.strip():
                thoughts.append(val.strip())

        for m in re.finditer(r"<think>(.*?)</think>", raw_content, flags=re.DOTALL | re.IGNORECASE):
            inner = m.group(1).strip()
            if inner:
                thoughts.append(inner)
        cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL | re.IGNORECASE)

        unclosed = re.search(r"<think>(.*)$", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if unclosed:
            if unclosed.group(1).strip():
                thoughts.append(unclosed.group(1).strip())
            cleaned = cleaned[: unclosed.start()]

        cleaned = cleaned.strip()
        if not cleaned:
            return "\n\n".join(thoughts), ""

        # Strip markdown decorations & collapse lines into one concise sentence
        lines = []
        for ln in cleaned.splitlines():
            s = re.sub(r"^(?:#+\s*|[-*•]\s+|\d+\.\s+)", "", ln.strip())
            s = re.sub(r"[*_`]+", "", s).strip()
            if s:
                lines.append(s)
        one_line = " ".join(lines)
        one_line = re.sub(r"\s+", " ", one_line).strip()
        # Keep only the first complete sentence (preserving decimals like 0.75x)
        m_end = re.search(r"^(.+?(?:[。！？]|(?<!\d)\.(?!\d)(?:\s|$)))", one_line)
        if m_end and len(m_end.group(1).strip()) >= 4:
            one_line = m_end.group(1).strip()
        return "\n\n".join(thoughts), one_line

    def _log_thought_trace(
        self,
        *,
        trace_id: str = "",
        session_id: str = "",
        trigger_source: str = "manual",
        battle_format: str,
        turn: int,
        phase: str,
        elapsed_ms: float,
        tool_calls_used: list[dict[str, Any]],
        thoughts: str,
        raw_content: str,
        final_advice: str,
        user_prompt: str = "",
        battle_snapshot: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        logger.info(
            "[T%s %s/%s] id=%s model=%s tools=%s advice=%s%s",
            turn,
            battle_format,
            phase,
            trace_id or "-",
            self.config.model,
            [t.get("tool") for t in tool_calls_used],
            final_advice or error or "",
            f" | thoughts={thoughts[:300]}" if thoughts else "",
        )
        log_path_str = (self.config.log_thoughts_path or "").strip()
        if not log_path_str:
            return
        try:
            lp = Path(log_path_str)
            lp.parent.mkdir(parents=True, exist_ok=True)
            snap = battle_snapshot or {}
            my_act = ", ".join(str(m.get("name", "?")) for m in (snap.get("my_active") or []) if isinstance(m, dict))
            opp_act = ", ".join(
                f"{m.get('name', '?')}({m.get('hp_pct', '?')}%)"
                for m in (snap.get("opponent_active") or [])
                if isinstance(m, dict)
            )
            bf_line = f"my=[{my_act or '-'}] vs opp=[{opp_act or '-'}] scene={snap.get('scene', phase)}"
            entry = (
                f"=== {ts} | id={trace_id} session={session_id} trigger={trigger_source} "
                f"format={battle_format} turn={turn} phase={phase} model={self.config.model} ({elapsed_ms:.1f}ms) ===\n"
                f"Battlefield: {bf_line}\n"
                + (f"UserPrompt:\n{user_prompt}\n" if user_prompt else "")
                + f"Tools: {json.dumps(tool_calls_used, ensure_ascii=False)}\n"
                f"Thoughts:\n{thoughts or '(none)'}\n"
                f"RawContent:\n{raw_content or '(empty)'}\n"
                f"FinalAdvice: {final_advice}\n"
                + (f"Error: {error}\n" if error else "")
                + "\n"
            )
            with lp.open("a", encoding="utf-8") as fh:
                fh.write(entry)
        except Exception:
            pass

    def _persist_trace(
        self,
        *,
        tool_ctx: ToolContext,
        trace_payload: dict[str, Any],
        frame_jpeg: bytes | None,
    ) -> None:
        try:
            tool_ctx.storage.save_llm_trace(trace_payload, frame_jpeg=frame_jpeg)
        except Exception as exc:
            logger.warning("Failed to persist LLM trace %s to SQLite: %s", trace_payload.get("trace_id"), exc)
        req = trace_payload.get("request") or {}
        self._log_thought_trace(
            trace_id=str(trace_payload.get("trace_id") or ""),
            session_id=str(trace_payload.get("session_id") or ""),
            trigger_source=str(trace_payload.get("trigger_source") or "manual"),
            battle_format=str(trace_payload.get("format") or "singles"),
            turn=int(trace_payload.get("turn") or 0),
            phase=str(trace_payload.get("phase") or "command"),
            elapsed_ms=float(trace_payload.get("elapsed_ms") or 0.0),
            tool_calls_used=list(trace_payload.get("tool_calls_used") or []),
            thoughts=str(trace_payload.get("thoughts") or ""),
            raw_content=str(trace_payload.get("raw_final_content") or ""),
            final_advice=str(trace_payload.get("final_advice") or ""),
            user_prompt=str(req.get("user_prompt") or ""),
            battle_snapshot=trace_payload.get("battle_snapshot"),
            error=trace_payload.get("error"),
        )

    @staticmethod
    def _resolve_battle_format(tool_ctx: ToolContext, explicit_format: str | None) -> str:
        if explicit_format in ("singles", "doubles"):
            return explicit_format
        if tool_ctx.pipeline is not None:
            sess = tool_ctx.pipeline.tracker.session
            if sess.format in ("singles", "doubles"):
                return sess.format
        active_team = tool_ctx.team_store.get_active_team()
        if active_team and active_team.format in ("singles", "doubles"):
            return active_team.format
        return "singles"

    def advise(
        self,
        tool_ctx: ToolContext,
        lang: str = "zh-Hant",
        turn: int = 1,
        phase: str = "command",
        battle_format: str | None = None,
        trigger_source: str = "manual",
        scene: str | None = None,
        frame_jpeg: bytes | None = None,
    ) -> CoachAdvice:
        """Run one OpenAI-compatible tool-calling cycle via MCP tools and return tactical advice."""
        t0 = time.perf_counter()
        fmt = self._resolve_battle_format(tool_ctx, battle_format)
        if not self.config.enabled:
            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=0.0,
                error="AI 顧問未啟用（請先配置並勾選啟用 OpenAI Compatible 模型）。",
            )

        trace_id = f"llm_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat()
        session_id, tactical, battle_snapshot = self._capture_battle_snapshot(
            tool_ctx, lang, fmt, turn, phase, scene
        )
        resolved_scene = str(battle_snapshot.get("scene") or scene or phase)

        if not self.config.base_url.strip() or not self.config.model.strip():
            err_msg = "請填寫有效的 API Base URL 與 Model 名稱。"
            trace_payload = {
                "trace_id": trace_id,
                "created_at": created_at,
                "session_id": session_id,
                "format": fmt,
                "turn": turn,
                "phase": phase,
                "scene": resolved_scene,
                "trigger_source": trigger_source,
                "lang": lang,
                "model": self.config.model,
                "status": "error",
                "elapsed_ms": 0.0,
                "request": {
                    "endpoint": "",
                    "model": self.config.model,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                    "context_length": self.config.context_length,
                    "max_tool_rounds": self.config.max_tool_rounds,
                    "tools_declared": [],
                    "fallback_toolless": False,
                    "system_prompt": "",
                    "user_prompt": "",
                    "user_prompt_sent": "",
                    "user_prompt_truncated": False,
                    "roster_summary": "",
                },
                "battle_snapshot": battle_snapshot,
                "rounds": [],
                "messages": [],
                "tool_calls_used": [],
                "usage_total": {},
                "thoughts": "",
                "raw_final_content": "",
                "final_advice": "",
                "error": err_msg,
            }
            self._persist_trace(tool_ctx=tool_ctx, trace_payload=trace_payload, frame_jpeg=frame_jpeg)
            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=0.0,
                error=err_msg,
                trace_id=trace_id,
            )

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        fmt_desc = "雙打對戰 (Doubles 4v4 / 2v2)" if fmt == "doubles" else "單打對戰 (Singles 3v3 / 1v1)"
        roster_summary = self._format_roster_summary(tool_ctx, lang, tactical=tactical)
        user_prompt = (
            f"目前對局賽制為「{fmt_desc}」，處於階段 `{phase}`（回合 {turn}）。\n"
            + (f"當前已知雙方陣容：\n{roster_summary}\n" if roster_summary else "")
            + "請調用 MCP 工具核實傷害、速度與對手未暴露招式機率後，僅輸出一句話的簡短實戰操作建議。"
        )
        sys_prompt = self._system_prompt(lang, self.config.extra_system_prompt, battle_format=fmt)
        total_char_budget = max(1000, int(max(512, self.config.context_length) * 2.0))
        tool_char_budget = max(800, min(total_char_budget, int(max(512, self.config.context_length) * 1.5)))
        user_prompt_sent = self._trim_for_context(user_prompt, total_char_budget)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt_sent},
        ]
        tools = get_openai_tool_schemas()
        declared_tool_names = [
            str((t.get("function") or {}).get("name") or "") for t in tools if isinstance(t, dict)
        ]
        tools_used: list[dict[str, Any]] = []
        collected_thoughts: list[str] = []
        rounds_trace: list[dict[str, Any]] = []
        usage_total: dict[str, int] = {}
        fallback_toolless = False
        send_ollama_num_ctx = ("ollama" in url.lower() or ":11434" in url.lower()) and self.config.context_length > 0

        def _accumulate_usage(u: dict[str, Any]) -> None:
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if isinstance(u.get(k), (int, float)):
                    usage_total[k] = usage_total.get(k, 0) + int(u[k])
            details = u.get("completion_tokens_details")
            if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), (int, float)):
                usage_total["reasoning_tokens"] = usage_total.get("reasoning_tokens", 0) + int(
                    details["reasoning_tokens"]
                )

        def _build_trace(
            *,
            status: str,
            elapsed_ms: float,
            final_messages: list[dict[str, Any]],
            raw_final_content: str,
            final_advice: str,
            error: str | None = None,
        ) -> dict[str, Any]:
            return {
                "trace_id": trace_id,
                "created_at": created_at,
                "session_id": session_id,
                "format": fmt,
                "turn": turn,
                "phase": phase,
                "scene": resolved_scene,
                "trigger_source": trigger_source,
                "lang": lang,
                "model": self.config.model,
                "status": status,
                "elapsed_ms": round(elapsed_ms, 1),
                "request": {
                    "endpoint": url,
                    "model": self.config.model,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                    "context_length": self.config.context_length,
                    "max_tool_rounds": self.config.max_tool_rounds,
                    "tools_declared": declared_tool_names,
                    "fallback_toolless": fallback_toolless,
                    "system_prompt": sys_prompt,
                    "user_prompt": user_prompt,
                    "user_prompt_sent": user_prompt_sent,
                    "user_prompt_truncated": len(user_prompt_sent) < len(user_prompt),
                    "roster_summary": roster_summary,
                },
                "battle_snapshot": battle_snapshot,
                "rounds": rounds_trace,
                "messages": final_messages,
                "tool_calls_used": tools_used,
                "usage_total": usage_total,
                "thoughts": "\n\n".join(collected_thoughts),
                "raw_final_content": raw_final_content,
                "final_advice": final_advice,
                "error": error,
            }

        own_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.config.timeout_s)
        try:
            for round_idx in range(1, max(1, self.config.max_tool_rounds) + 2):
                body: dict[str, Any] = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                }
                if self.config.max_tokens > 0:
                    body["max_tokens"] = self.config.max_tokens
                if send_ollama_num_ctx:
                    body["options"] = {"num_ctx": self.config.context_length}
                if tools:
                    body["tools"] = tools
                    body["tool_choice"] = "auto"

                round_t0 = time.perf_counter()
                resp = client.post(url, headers=headers, json=body)
                round_elapsed_ms = (time.perf_counter() - round_t0) * 1000.0
                if resp.status_code == 400 and (tools or send_ollama_num_ctx):
                    # Fallback for OpenAI-compatible servers that reject `tools` or Ollama `options`
                    err_snippet = (resp.text or "")[:1000]
                    fb_record: dict[str, Any] = {
                        "round": round_idx,
                        "http_status": resp.status_code,
                        "elapsed_ms": round(round_elapsed_ms, 1),
                        "fallback_triggered": True,
                        "error_body": err_snippet,
                        "tool_calls": [],
                    }
                    send_ollama_num_ctx = False
                    if tools:
                        tools = []
                        fallback_toolless = True
                        fb_t0 = time.perf_counter()
                        fb_result = dispatch_mcp_tool("get_tactical_context", {"lang": lang}, ctx=tool_ctx)
                        fb_ms = (time.perf_counter() - fb_t0) * 1000.0
                        fb_raw = json.dumps(fb_result, ensure_ascii=False)
                        ctx_json = self._trim_for_context(fb_raw, tool_char_budget)
                        tools_used.append({"tool": "get_tactical_context", "args": {"lang": lang}, "mode": "fallback_embed"})
                        fb_record["tool_calls"].append(
                            {
                                "tool": "get_tactical_context",
                                "mode": "fallback_embed",
                                "args": {"lang": lang},
                                "elapsed_ms": round(fb_ms, 1),
                                "result_chars": len(fb_raw),
                                "sent_chars": len(ctx_json),
                                "truncated": len(ctx_json) < len(fb_raw),
                                "result": fb_result,
                                "sent_content": ctx_json,
                            }
                        )
                        embedded_prompt = self._trim_for_context(
                            f"{user_prompt}\n\n當前結構化局面數據(MCP):\n{ctx_json}",
                            total_char_budget,
                        )
                        user_prompt_sent = embedded_prompt
                        messages = [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": embedded_prompt},
                        ]
                    rounds_trace.append(fb_record)
                    continue

                if resp.status_code >= 400:
                    err_snippet = (resp.text or "")[:1500]
                    rounds_trace.append(
                        {
                            "round": round_idx,
                            "http_status": resp.status_code,
                            "elapsed_ms": round(round_elapsed_ms, 1),
                            "error_body": err_snippet,
                            "tool_calls": [],
                        }
                    )
                    resp.raise_for_status()

                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tool_calls = msg.get("tool_calls") or []
                round_thought, cleaned_piece = self._extract_thought_and_clean_advice(msg)
                if round_thought:
                    collected_thoughts.append(round_thought)

                round_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                if round_usage:
                    _accumulate_usage(round_usage)

                round_record: dict[str, Any] = {
                    "round": round_idx,
                    "http_status": resp.status_code,
                    "elapsed_ms": round(round_elapsed_ms, 1),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": round_usage,
                    "assistant_thought": round_thought,
                    "assistant_raw_content": str(msg.get("content") or ""),
                    "tool_calls": [],
                }

                if tool_calls:
                    messages.append(msg)
                    for tc in tool_calls:
                        fn_info = tc.get("function") or {}
                        fn_name = fn_info.get("name", "")
                        raw_args = fn_info.get("arguments") or "{}"
                        try:
                            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except Exception:
                            args = {}
                        if fn_name == "get_tactical_context" and "lang" not in args:
                            args["lang"] = lang
                        tc_t0 = time.perf_counter()
                        result = dispatch_mcp_tool(fn_name, args, ctx=tool_ctx)
                        tc_elapsed_ms = (time.perf_counter() - tc_t0) * 1000.0
                        tools_used.append({"tool": fn_name, "args": args})
                        raw_serialized = json.dumps(result, ensure_ascii=False)
                        serialized = self._trim_for_context(raw_serialized, tool_char_budget)
                        round_record["tool_calls"].append(
                            {
                                "id": tc.get("id", fn_name),
                                "tool": fn_name,
                                "args": args,
                                "elapsed_ms": round(tc_elapsed_ms, 1),
                                "result_chars": len(raw_serialized),
                                "sent_chars": len(serialized),
                                "truncated": len(serialized) < len(raw_serialized),
                                "result": result,
                                "sent_content": serialized,
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", fn_name),
                                "content": serialized,
                            }
                        )
                    rounds_trace.append(round_record)
                    continue

                rounds_trace.append(round_record)
                final_messages = list(messages) + [msg]
                final_text = cleaned_piece or "（模型未返回有效文本建議）"
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                trace_payload = _build_trace(
                    status="ok",
                    elapsed_ms=elapsed_ms,
                    final_messages=final_messages,
                    raw_final_content=str(msg.get("content") or ""),
                    final_advice=final_text,
                )
                self._persist_trace(tool_ctx=tool_ctx, trace_payload=trace_payload, frame_jpeg=frame_jpeg)
                return CoachAdvice(
                    turn=turn,
                    phase=phase,
                    text=final_text,
                    model=self.config.model,
                    elapsed_ms=elapsed_ms,
                    tool_calls_used=tools_used,
                    trace_id=trace_id,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = "模型工具調用輪數達到上限，未輸出最終文本。"
            trace_payload = _build_trace(
                status="error",
                elapsed_ms=elapsed_ms,
                final_messages=list(messages),
                raw_final_content="",
                final_advice="",
                error=err_msg,
            )
            self._persist_trace(tool_ctx=tool_ctx, trace_payload=trace_payload, frame_jpeg=frame_jpeg)
            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=elapsed_ms,
                tool_calls_used=tools_used,
                error=err_msg,
                trace_id=trace_id,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_str = str(exc)
            if rounds_trace and rounds_trace[-1].get("error_body"):
                err_str = f"{err_str} | {str(rounds_trace[-1]['error_body'])[:300]}"
            trace_payload = _build_trace(
                status="error",
                elapsed_ms=elapsed_ms,
                final_messages=list(messages),
                raw_final_content="",
                final_advice="",
                error=err_str,
            )
            self._persist_trace(tool_ctx=tool_ctx, trace_payload=trace_payload, frame_jpeg=frame_jpeg)
            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=elapsed_ms,
                tool_calls_used=tools_used,
                error=err_str,
                trace_id=trace_id,
            )
        finally:
            if own_client:
                client.close()
