"""Read-only sync of plaintext official season meta statistics (pdetail-*.json) from Android external cache."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from poke_helper.capture.adb_capture import resolve_adb_binary

REMOTE_CACHE_DIR = "/sdcard/Android/data/jp.pokemon.pokemonchampions/cache/r"


def sync_pdetail_from_device(
    target_dir: str | Path,
    serial: str | None = None,
    adb_path: str | None = None,
) -> list[Path]:
    """Pull plaintext *_pdetail-*.json season statistics from Android external cache (read-only)."""
    adb = resolve_adb_binary(adb_path)
    prefix = [adb] + (["-s", serial] if serial else [])
    dest = Path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        prefix + ["shell", f"ls {REMOTE_CACHE_DIR}"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "手機當前 cache/r 暫無排位賽季統計緩存（遊戲退出後會自動清理該臨時目錄）；"
            "請在手機打開遊戲進入「級別對戰」介面後再點擊同步。"
        )
    listing = proc.stdout
    synced: list[Path] = []
    for fname in listing.splitlines():
        fname = fname.strip()
        if not fname.endswith(".json") or "pdetail" not in fname:
            continue
        raw = subprocess.check_output(
            prefix + ["exec-out", "cat", f"{REMOTE_CACHE_DIR}/{fname}"],
            timeout=15,
        )
        # Validate JSON before saving
        json.loads(raw.decode("utf-8"))
        out_path = dest / fname
        out_path.write_bytes(raw)
        synced.append(out_path)
    return synced
