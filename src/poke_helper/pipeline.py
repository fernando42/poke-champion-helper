"""Threaded battle pipeline connecting FrameSource -> FrameParser -> BattleTracker -> BattleAdvisor."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2

from poke_helper.assistant.advisor import BattleAdvisor
from poke_helper.assistant.llm_advisor import OpenAIMcpCoach
from poke_helper.assistant.meta_stats import MetaStatsStore
from poke_helper.assistant.pokedex_data import PokedexDB, get_pokedex_db
from poke_helper.capture.adb_capture import AdbStreamCapture
from poke_helper.capture.base import FrameSource
from poke_helper.capture.meta_sync import sync_pdetail_from_device
from poke_helper.capture.replay_capture import ReplayCapture
from poke_helper.capture.window_capture import WindowCapture
from poke_helper.config import get_settings
from poke_helper.mcp_server import ToolContext
from poke_helper.state.battle_tracker import BattleTracker
from poke_helper.state.storage import BattleStorage
from poke_helper.state.team_store import TeamStore
from poke_helper.vision.frame_parser import FrameParser
from poke_helper.vision.roi import RoiProfile, default_roi_profile_path, load_roi_profile
from poke_helper.vision.scene_classifier import SceneType


class BattlePipeline:
    """Manages one active live or replay analysis loop with thread-safe snapshots."""

    def __init__(
        self,
        db_path: str | Path = "data/battles.db",
        meta_dir: str | Path = "data/meta_cache",
        roi_path: str | Path | None = None,
        teams_path: str | Path = "data/teams.json",
        llm_config_path: str | Path | None = None,
    ) -> None:
        self.db: PokedexDB = get_pokedex_db()
        self.roi_path = Path(roi_path) if roi_path else default_roi_profile_path()
        self.profile: RoiProfile = load_roi_profile(self.roi_path)
        self.meta = MetaStatsStore(cache_dir=meta_dir, db=self.db)
        self.storage = BattleStorage(db_path=db_path)
        self.team_store = TeamStore(path=teams_path, db=self.db)
        self.parser = FrameParser(profile=self.profile, db=self.db)
        self.tracker = BattleTracker(db=self.db, team_store=self.team_store)
        self.advisor = BattleAdvisor(db=self.db, meta=self.meta)
        self.llm_coach = OpenAIMcpCoach(config_path=llm_config_path)

        # Bind currently active user team immediately if configured
        active_team = self.team_store.get_active_team()
        if active_team:
            self.tracker.apply_user_team(active_team)
        self.parser.format_hint = self.tracker.session.format

        self._lock = threading.RLock()
        self._source: FrameSource | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._mode = "idle"
        self._last_scene = "unknown"
        self._last_error: str | None = None
        self._adb_serial: str | None = None
        self._last_meta_sync_ts: float = 0.0
        self._meta_sync_busy: bool = False
        self._ai_busy: bool = False
        self._latest_ai_advice: dict[str, Any] | None = None
        self._last_ai_trigger_key: str = ""
        self._last_frame: Any | None = None
        self.display_lang: str = get_settings().lang
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    def add_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.append(cb)

    def remove_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    def _notify(self) -> None:
        snap = self.snapshot()
        for cb in list(self._listeners):
            try:
                cb(snap)
            except Exception:
                pass

    def set_language(self, lang: str) -> dict[str, Any]:
        if lang in ("zh-Hant", "zh-Hans", "en", "ja", "ko"):
            with self._lock:
                self.display_lang = lang
            self._notify()
        return self.snapshot()

    def tool_context(self) -> ToolContext:
        return ToolContext(
            db=self.db,
            meta=self.meta,
            team_store=self.team_store,
            storage=self.storage,
            api_url=get_settings().api_url,
            pipeline=self,
        )

    def bind_active_team(self) -> None:
        with self._lock:
            active = self.team_store.get_active_team()
            if not self.tracker.has_battle_progressed() or self.tracker.session.ended_at is not None:
                self.tracker.reset()
                self._latest_ai_advice = None
                self._last_ai_trigger_key = ""
            elif active:
                self.tracker.apply_user_team(active)
            self.parser.format_hint = self.tracker.session.format
        self._notify()

    def capture_last_frame_jpeg(self, max_width: int = 960, quality: int = 75) -> bytes | None:
        """Encode the most recent captured BGR frame as a compact JPEG thumbnail for trace debugging."""
        with self._lock:
            frame = self._last_frame
        if frame is None:
            return None
        try:
            h, w = frame.shape[:2]
            img = frame
            if w > max_width > 0:
                new_h = max(1, int(round(h * (max_width / float(w)))))
                img = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                return None
            return buf.tobytes()
        except Exception:
            return None

    def trigger_ai_advice_async(self, force: bool = False) -> bool:
        """Run OpenAI-compatible MCP coach in a background thread without blocking video/OCR."""
        if not self.llm_coach.config.enabled:
            return False
        with self._lock:
            if self._ai_busy:
                return False
            sess = self.tracker.session
            trig_key = f"{sess.session_id}|{sess.phase}|{sess.turn}|{sess.format}"
            if not force and trig_key == self._last_ai_trigger_key:
                return False
            self._last_ai_trigger_key = trig_key
            self._ai_busy = True
            lang = self.display_lang
            turn = sess.turn
            phase = sess.phase
            battle_format = sess.format
            scene = self._last_scene
        frame_jpeg = self.capture_last_frame_jpeg()
        self._notify()

        def _worker() -> None:
            try:
                res = self.llm_coach.advise(
                    self.tool_context(),
                    lang=lang,
                    turn=turn,
                    phase=phase,
                    battle_format=battle_format,
                    trigger_source="auto",
                    scene=scene,
                    frame_jpeg=frame_jpeg,
                )
                with self._lock:
                    self._latest_ai_advice = res.to_dict()
            finally:
                with self._lock:
                    self._ai_busy = False
                self._notify()

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def trigger_ai_advice_sync(self) -> dict[str, Any]:
        """Run OpenAI-compatible MCP coach synchronously (for manual button / API call)."""
        with self._lock:
            self._ai_busy = True
            lang = self.display_lang
            turn = self.tracker.session.turn
            phase = self.tracker.session.phase
            battle_format = self.tracker.session.format
            scene = self._last_scene
        frame_jpeg = self.capture_last_frame_jpeg()
        self._notify()
        try:
            res = self.llm_coach.advise(
                self.tool_context(),
                lang=lang,
                turn=turn,
                phase=phase,
                battle_format=battle_format,
                trigger_source="manual",
                scene=scene,
                frame_jpeg=frame_jpeg,
            )
            out = res.to_dict()
            with self._lock:
                self._latest_ai_advice = out
                self._last_ai_trigger_key = f"{self.tracker.session.session_id}|{phase}|{turn}|{battle_format}"
            return out
        finally:
            with self._lock:
                self._ai_busy = False
            self._notify()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            active_team = self.team_store.get_team(self.tracker.bound_team_id) or self.team_store.get_active_team()
            return {
                "running": self._running,
                "mode": self._mode,
                "scene": self._last_scene,
                "lang": self.display_lang,
                "last_error": self._last_error,
                "session": self.tracker.session.model_dump(),
                "advice": self.advisor.build_advice(self.tracker.session, lang=self.display_lang),
                "metrics": self.parser.metrics.to_dict(),
                "meta_files": self.meta.loaded_files,
                "meta_entries": self.meta.entry_count,
                "active_team": {
                    "team_id": active_team.team_id,
                    "name": active_team.name,
                    "format": active_team.format,
                    "member_count": len(active_team.members),
                } if active_team else None,
                "teams_count": len(self.team_store.teams),
                "llm_enabled": self.llm_coach.config.enabled,
                "llm_auto": self.llm_coach.config.auto_advise_realtime,
                "ai_busy": self._ai_busy,
                "ai_advice": self._latest_ai_advice,
            }

    def reset_session(self) -> dict[str, Any]:
        with self._lock:
            if self.tracker.session.events:
                self.storage.save(self.tracker.finish())
            self.parser.reset()
            self.tracker.reset()
            self.parser.format_hint = self.tracker.session.format
            self._last_scene = "unknown"
            self._last_error = None
            self._latest_ai_advice = None
            self._last_ai_trigger_key = ""
        self._notify()
        return self.snapshot()

    def reload_catalog(self) -> dict[str, int]:
        """Hot-reload PokedexDB (data/catalog + catalog_overrides.yaml) and MetaStatsStore in memory."""
        with self._lock:
            new_db = PokedexDB()
            self.db = new_db
            self.parser.db = new_db
            self.tracker.db = new_db
            self.meta.db = new_db
            self.advisor.db = new_db
            self.meta.reload()
            counts = {
                "pokemon": len(new_db.pokemon),
                "moves": len(new_db.moves),
                "abilities": len(new_db.abilities),
                "items": len(new_db.items),
            }
        self._notify()
        return counts

    def reload_profile(self, profile: RoiProfile) -> None:
        with self._lock:
            self.profile = profile
            self.parser.profile = profile

    def start_adb(
        self,
        serial: str | None = None,
        size: str = "1600x720",
        fps: float = 5.0,
        enable_live_subtitle_ocr: bool = True,
    ) -> None:
        self.stop()
        self._adb_serial = serial
        self.parser.enable_live_subtitle_ocr = enable_live_subtitle_ocr
        src = AdbStreamCapture(serial=serial, size=size, target_fps=fps)
        self._start_source(src, mode=f"adb:{serial or 'auto'} ({size} @ {fps}fps)")

    def _try_auto_sync_meta_async(self, min_interval_s: float = 15.0) -> None:
        """Silently pull newly cached pdetail-*.json periodically during ADB capture."""
        now = time.monotonic()
        if self._meta_sync_busy or (now - self._last_meta_sync_ts) < min_interval_s:
            return
        self._meta_sync_busy = True
        self._last_meta_sync_ts = now

        def _worker() -> None:
            try:
                synced = sync_pdetail_from_device(self.meta.cache_dir, serial=self._adb_serial)
                if synced:
                    self.meta.reload()
                    self._notify()
            except Exception:
                pass
            finally:
                self._meta_sync_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def start_window(self, monitor_index: int = 1, fps: float = 2.0) -> None:
        self.stop()
        src = WindowCapture(monitor_index=monitor_index, target_fps=fps)
        self._start_source(src, mode=f"window:monitor-{monitor_index}")

    def start_replay(self, path: str | Path, fps: float = 2.0, blocking: bool = False) -> dict[str, Any]:
        self.stop()
        src = ReplayCapture(path, sample_fps=fps)
        if blocking:
            with self._lock:
                self._source = src
                self._running = True
                self._mode = f"replay:{Path(path).name}"
                self._last_error = None
            self._run_loop(src)
            return self.snapshot()
        self._start_source(src, mode=f"replay:{Path(path).name}")
        return self.snapshot()

    def _start_source(self, source: FrameSource, mode: str) -> None:
        with self._lock:
            self._source = source
            self._running = True
            self._mode = mode
            self._last_error = None
            self._thread = threading.Thread(target=self._run_loop, args=(source,), daemon=True)
            self._thread.start()
        self._notify()

    def _run_loop(self, source: FrameSource) -> None:
        try:
            with source:
                for frame in source.frames():
                    if not self._running:
                        break
                    obs = self.parser.parse_frame(
                        frame.image,
                        timestamp_s=frame.timestamp_s,
                        frame_index=frame.frame_index,
                    )
                    self.parser.metrics.dropped_frames = int(getattr(source, "dropped_frames", 0) or 0)
                    with self._lock:
                        self._last_frame = frame.image
                        # Auto-archive finished/progressed match and roll over on next match's Preview/Intro
                        rolled_over = False
                        if obs.scene in (SceneType.TEAM_PREVIEW, SceneType.BATTLE_INTRO) and (
                            self.tracker.session.ended_at is not None or self.tracker.has_battle_progressed()
                        ):
                            if self.tracker.session.events:
                                self.storage.save(self.tracker.finish())
                            self.tracker.reset()
                            self.parser.reset_for_new_battle()
                            self.parser.format_hint = self.tracker.session.format
                            self._latest_ai_advice = None
                            self._last_ai_trigger_key = ""
                            rolled_over = True
                    if rolled_over:
                        obs = self.parser.parse_frame(
                            frame.image,
                            timestamp_s=frame.timestamp_s,
                            frame_index=frame.frame_index,
                        )
                    with self._lock:
                        self._last_scene = obs.scene.value
                        new_events = self.tracker.ingest(obs)
                        self.parser.format_hint = self.tracker.session.format
                        if self.tracker.just_ended and self.tracker.session.events:
                            self.storage.save(self.tracker.session)
                        is_adb = self._mode.startswith("adb:")
                        should_broadcast = (
                            rolled_over
                            or self.tracker.just_ended
                            or bool(new_events)
                            or obs.ocr_triggered
                            or (frame.frame_index % 4 == 0)
                        )
                        ready_for_ai = (
                            self.tracker.session.ended_at is None
                            and self.llm_coach.config.enabled
                            and self.llm_coach.config.auto_advise_realtime
                            and (
                                (obs.scene == SceneType.TEAM_PREVIEW and bool(obs.player_team_preview))
                                or (
                                    obs.scene == SceneType.COMMAND_SELECT
                                    and bool(self.tracker.session.player_actives)
                                    and bool(self.tracker.session.opponent_actives)
                                )
                            )
                        )
                    if is_adb:
                        self._try_auto_sync_meta_async()
                    if ready_for_ai:
                        self.trigger_ai_advice_async(force=False)
                    if should_broadcast:
                        self._notify()
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._running = False
                self._mode = "idle"
                if self.tracker.session.events:
                    self.storage.save(self.tracker.session)
            self._notify()

    def stop(self) -> dict[str, Any]:
        src = None
        th = None
        with self._lock:
            self._running = False
            src = self._source
            th = self._thread
        if src is not None:
            try:
                src.stop()
            except Exception:
                pass
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        with self._lock:
            self._source = None
            self._thread = None
            self._mode = "idle"
            self._last_frame = None
            if self.tracker.session.events:
                self.storage.save(self.tracker.session)
        self._notify()
        return self.snapshot()
