"""Read-only sync of plaintext official season meta statistics (pdetail-*.json) from Android external cache."""

from __future__ import annotations

import json
import re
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
        err_text = (proc.stderr or proc.stdout or "").strip()
        if "no devices" in err_text.lower() or "unauthorized" in err_text.lower() or "offline" in err_text.lower():
            raise RuntimeError(f"ADB 未連接到可用手機：{err_text}")
        raise RuntimeError(
            "手機當前尚未生成 cache/r 賽季緩存：該目錄由遊戲在「正式配對進入選隊預覽」時動態下載。"
            "開始一局級別對戰時點擊同步，或直接開啟 ADB 實時流（進入選隊畫面後會自動靜默同步並永久保存在電腦本地）。"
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
        # Remove older daily snapshot of the exact same season/mode & shard index (e.g. 9_rs..._pdetail-1.json)
        m = re.match(r"^([^_]+_[^_]+)_\d+_(pdetail-\d+\.json)$", fname)
        if m:
            season_mode, shard_tail = m.group(1), m.group(2)
            for old in dest.glob(f"{season_mode}_*_{shard_tail}"):
                if old.name != fname:
                    old.unlink(missing_ok=True)
        out_path = dest / fname
        out_path.write_bytes(raw)
        synced.append(out_path)
    return synced
