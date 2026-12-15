# Pokémon Champions Helper (Singles v1)

Non-invasive, read-only visual battle recorder and competitive assistant for **Pokémon Champions** (Android via ADB hardware H.264 stream, Windows capture, or offline `.h264`/`.mp4` replay).

## Key Features
- **Zero-intrusion & low overhead**: Offloads video encoding to the Android hardware H.264 encoder (`adb exec-out screenrecord`), samples at 2 FPS on PC with ROI frame-diff gating (~90% frames skipped, ~1-2% total PC CPU).
- **Hands-free automatic battle recording**: Tracks active Pokémon, exact opponent HP %, exact player HP, move PP changes, and live battle subtitles without requiring manual clicks.
- **In-Battle History Modal Ground-Truth Sync**: When you happen to open the in-battle History Log (`< 回合 N >`), automatically parses red/blue faction pills, exact numeric HP deltas, and stitches scrolled pages to archive the match permanently.
- **Official Season Meta Integration (`pdetail-*.json`)**: Read-only sync of cached official season statistics to predict unrevealed opponent moves, items, abilities, natures, and training spreads.
- **Local Web Dashboard & Visual ROI Calibrator**: Live HUD, 50-level Speed Tier comparison, Damage Calculator & reverse-calc helper, match history archive, and drag-and-drop ROI calibration.

## Quick Start
```powershell
.\.venv\Scripts\python.exe -m poke_helper.cli serve
```
Then open `http://127.0.0.1:8765`.
