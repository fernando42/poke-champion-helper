"""Configurable OpenAI-compatible real-time AI Battle Coach invoking MCP tools."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel

from poke_helper.config import env_bool, env_float, env_int, env_optional_str, load_project_env
from poke_helper.mcp_server import ToolContext, dispatch_mcp_tool, get_openai_tool_schemas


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "phase": self.phase,
            "text": self.text,
            "model": self.model,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "tool_calls_used": self.tool_calls_used,
            "error": self.error,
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
    def _system_prompt(lang: str, extra: str = "") -> str:
        lang_hint = {
            "zh-Hant": "請務必使用「繁體中文」及寶可夢官方繁中譯名回答。",
            "zh-Hans": "请务必使用「简体中文」及宝可梦官方简中译名回答。",
            "en": "Respond in English using official Pokémon names.",
            "ja": "日本語と公式ポケモン用語で回答してください。",
            "ko": "한국어와 공식 포켓몬 명칭으로 답변하세요.",
        }.get(lang, "請使用繁體中文回答。")
        base = (
            "You are a Master-tier Pokémon Champions competitive battle coach (Singles 3v3 & Doubles 4v4).\n"
            "CRITICAL RULES:\n"
            "1. ALWAYS call `get_tactical_context` first before recommending any move.\n"
            "2. NEVER guess base stats, speeds, or damage numbers — rely ONLY on the MCP tools "
            "(use `calculate_damage_tool`, `compare_speeds`, or `lookup_pokemon` to verify bench switch-ins).\n"
            "3. Keep your response concise, structured, and scannable in 5 seconds during a live turn timer:\n"
            "   - **推薦操作（首選 / 備選）**: In Doubles, specify BOTH Left and Right Pokémon's move + target (or switch-in).\n"
            "   - **威脅與未暴露預警**: Highlight opponent's highest-probability unrevealed moves/items (e.g. Protect, Scarf, Sash) and speed order.\n"
            "   - **聯防/後手預案**: Briefly note safe switch-ins from my_bench.\n"
            f"4. {lang_hint}"
        )
        if extra.strip():
            base += f"\nUser extra preference:\n{extra.strip()}"
        return base

    def advise(
        self,
        tool_ctx: ToolContext,
        lang: str = "zh-Hant",
        turn: int = 1,
        phase: str = "command",
    ) -> CoachAdvice:
        """Run one OpenAI-compatible tool-calling cycle via MCP tools and return tactical advice."""
        t0 = time.perf_counter()
        if not self.config.enabled:
            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=0.0,
                error="AI 顧問未啟用（請先配置並勾選啟用 OpenAI Compatible 模型）。",
            )
        if not self.config.base_url.strip() or not self.config.model.strip():
            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=0.0,
                error="請填寫有效的 API Base URL 與 Model 名稱。",
            )

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        user_prompt = (
            f"目前對局處於階段 `{phase}`（回合 {turn}）。請調用 MCP 工具查看最新實戰局面與雙方精靈數值，"
            "並給出本回合最優操作建議。"
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt(lang, self.config.extra_system_prompt)},
            {"role": "user", "content": user_prompt},
        ]
        tools = get_openai_tool_schemas()
        tools_used: list[dict[str, Any]] = []

        own_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.config.timeout_s)
        try:
            for _round in range(max(1, self.config.max_tool_rounds) + 1):
                body: dict[str, Any] = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                }
                if tools:
                    body["tools"] = tools
                    body["tool_choice"] = "auto"

                resp = client.post(url, headers=headers, json=body)
                if resp.status_code == 400 and tools:
                    # Fallback for local models that do not support OpenAI `tools` parameter
                    tools = []
                    ctx_json = json.dumps(
                        dispatch_mcp_tool("get_tactical_context", {"lang": lang}, ctx=tool_ctx),
                        ensure_ascii=False,
                    )
                    tools_used.append({"tool": "get_tactical_context", "args": {"lang": lang}, "mode": "fallback_embed"})
                    messages = [
                        {"role": "system", "content": self._system_prompt(lang, self.config.extra_system_prompt)},
                        {"role": "user", "content": f"{user_prompt}\n\n當前結構化局面數據(MCP):\n{ctx_json}"},
                    ]
                    continue

                resp.raise_for_status()
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tool_calls = msg.get("tool_calls") or []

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
                        result = dispatch_mcp_tool(fn_name, args, ctx=tool_ctx)
                        tools_used.append({"tool": fn_name, "args": args})
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", fn_name),
                                "content": json.dumps(result, ensure_ascii=False),
                            }
                        )
                    continue

                text = (msg.get("content") or "").strip()
                return CoachAdvice(
                    turn=turn,
                    phase=phase,
                    text=text or "（模型未返回有效文本建議）",
                    model=self.config.model,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    tool_calls_used=tools_used,
                )

            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                tool_calls_used=tools_used,
                error="模型工具調用輪數達到上限，未輸出最終文本。",
            )
        except Exception as exc:
            return CoachAdvice(
                turn=turn,
                phase=phase,
                text="",
                model=self.config.model,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                tool_calls_used=tools_used,
                error=str(exc),
            )
        finally:
            if own_client:
                client.close()
