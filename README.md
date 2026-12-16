# Pokémon Champions Helper (Singles 3v3 & Doubles 4v4)

Non-invasive, read-only visual battle recorder, team roster manager, MCP server, and competitive assistant for **Pokémon Champions** (Android via ADB hardware H.264 stream, Windows capture, or offline `.h264`/`.mp4` replay).

## Key Features
- **Zero-intrusion & low overhead**: Offloads video encoding to the Android hardware H.264 encoder (`adb exec-out screenrecord`), samples at 2 FPS on PC with ROI frame-diff gating (~90% frames skipped).
- **Singles 3v3 & Doubles 4v4 Battle Tracking**: Automatic active Pokémon tracking, opponent HP %, exact player HP, move PP changes, Speed-Order proof inference (respecting move priorities from structured catalog), and live Left/Right Doubles command cancellation handling.
- **5-Language Official Catalog**: Supports `zh-Hant`, `zh-Hans`, `en`, `ja`, and `ko` official Pokémon/move/ability/item/nature names (`data/catalog/*.json`).
- **User Team Roster & 2-Page Team Sheet OCR (`TeamStore`)**:
  - Upload screenshots or grab directly over ADB from either the **能力 (Abilities & Moves)** or **狀態 (Lv50 Stats / 0–32 SP / Pink-Cyan Nature Arrows)** 3×2 team screens to automatically merge all 6 Pokémon into an editable roster (`data/teams.json`).
  - Also supports Pokémon Showdown paste import and Champions Lv50 hex-SP (`0..32`, `/66`) automatic stat calculation.
  - Active team exact stats, moves, abilities, natures, and items automatically feed into the Speed Board, Damage Estimator, and MCP tactical context during battles.
- **Official Season Meta Integration (`pdetail-*.json`)**: Read-only sync of cached official season statistics with decoded hex-SP spreads (`0x00..0x20`) to predict unrevealed opponent moves, items, abilities, and natures.
- **Standard MCP Server (`poke-helper mcp`)**: Exposes structured battle state, user team builds, damage/speed calculators, reverse inference, season meta, and replay history over `stdio`, `streamable-http`, or `sse`.
- **Optional Real-Time OpenAI-Compatible AI Coach**: Strictly opt-in (`LLMConfig.enabled`, off by default in `configs/llm_config.local.yaml`). Configure any OpenAI-compatible API (`http://127.0.0.1:11434/v1` Ollama/vLLM, OpenAI, etc.) in the Web Dashboard to automatically invoke MCP tools on Team Preview and each new turn's Command Select and stream real-time move/switch recommendations over `/ws/live`.

## Quick Start

### 1. Start Web Dashboard & Live Capture Server
```powershell
.\.venv\Scripts\python.exe -m poke_helper.cli serve
```
Then open `http://127.0.0.1:8765`.
- Use **「🎒 我的隊伍」** to upload your **能力** + **狀態** team screenshots (or click **「📱 從手機當前畫面抓取錄入」** / import a Showdown Paste) and activate your team.
- Optionally expand **「⚙️ OpenAI 接口配置」** on the live tab to enable real-time OpenAI-compatible + MCP tactical recommendations.

### 2. Run the Standalone MCP Server (for Claude Desktop / Cursor / External Agents)
```powershell
# stdio transport (for Claude Desktop / Cursor mcpServers config)
.\.venv\Scripts\python.exe -m poke_helper.cli mcp --transport stdio

# streamable-http transport
.\.venv\Scripts\python.exe -m poke_helper.cli mcp --transport streamable-http --port 8766
```
Note: External MCP clients read live state from `http://127.0.0.1:8765/api/status` when `poke-helper serve` is running, or fall back cleanly to `data/battles.db` + `data/teams.json` offline.

### 3. Environment Variables (`.env`)
Copy `.env.example` to `.env` (already gitignored) to customize bind host/port (`POKE_HELPER_HOST=0.0.0.0`, `POKE_HELPER_PORT=8765`, `POKE_HELPER_MCP_HOST=0.0.0.0`), ADB serial, display language, data paths, and `POKE_HELPER_LLM_*` defaults. Explicit CLI flags and `configs/llm_config.local.yaml` override `.env` values.
