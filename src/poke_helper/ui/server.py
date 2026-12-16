"""FastAPI server exposing live WebSocket updates, capture controls, ROI calibrator, and replay archive."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from poke_helper.assistant.damage_calc import calculate_damage, reverse_infer_offense
from poke_helper.capture.adb_capture import capture_single_screenshot, get_installed_game_version, list_adb_devices
from poke_helper.capture.meta_sync import sync_pdetail_from_device
from poke_helper.data.catalog_builder import build_structured_catalog, read_catalog_meta, save_catalog_game_version
from poke_helper.pipeline import BattlePipeline
from poke_helper.state.storage import export_session_markdown
from poke_helper.vision.hp_bar import estimate_hp_percent
from poke_helper.vision.roi import RoiProfile, crop_norm, save_roi_profile

STATIC_DIR = Path(__file__).resolve().parent / "static"


class LanguageRequest(BaseModel):
    lang: str = "zh-Hant"  # "zh-Hant" | "zh-Hans" | "en" | "ja" | "ko"


class StartCaptureRequest(BaseModel):
    mode: str = "adb"  # "adb" | "window" | "replay"
    serial: str | None = None
    size: str = "1600x720"
    fps: float = 2.0
    replay_path: str | None = None
    enable_live_subtitle_ocr: bool = True


class ManualEventRequest(BaseModel):
    side: str = "opponent"
    actor: str
    move: str | None = None
    item: str | None = None
    ability: str | None = None
    note: str | None = None


class DamageCalcRequest(BaseModel):
    attacker: str
    defender: str
    move: str
    attacker_ev: int = 252
    attacker_nature: float = 1.0
    defender_hp_ev: int = 0
    defender_def_ev: int = 0
    item_mult: float = 1.0
    is_crit: bool = False
    observed_damage: int | None = None
    defender_hp_override: int | None = None


def create_app(
    db_path: str | Path = "data/battles.db",
    meta_dir: str | Path = "data/meta_cache",
    roi_path: str | Path | None = None,
) -> FastAPI:
    pipeline = BattlePipeline(db_path=db_path, meta_dir=meta_dir, roi_path=roi_path)
    ws_clients: set[WebSocket] = set()
    main_loop: asyncio.AbstractEventLoop | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal main_loop
        main_loop = asyncio.get_running_loop()
        try:
            yield
        finally:
            pipeline.stop()

    app = FastAPI(title="Pokémon Champions Helper", version="0.1.0", lifespan=lifespan)
    app.state.pipeline = pipeline

    def _on_pipeline_update(snapshot: dict[str, Any]) -> None:
        if main_loop is None or not ws_clients:
            return
        for ws in list(ws_clients):
            asyncio.run_coroutine_threadsafe(_safe_send(ws, snapshot), main_loop)

    async def _safe_send(ws: WebSocket, payload: dict[str, Any]) -> None:
        try:
            await ws.send_json(payload)
        except Exception:
            ws_clients.discard(ws)

    pipeline.add_listener(_on_pipeline_update)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        snap = pipeline.snapshot()
        try:
            snap["adb_devices"] = list_adb_devices()
        except Exception:
            snap["adb_devices"] = []
        return snap

    @app.get("/api/catalog")
    async def get_catalog(lang: str | None = None) -> dict[str, Any]:
        use_lang = lang or pipeline.display_lang
        return {
            "lang": use_lang,
            "pokemon": [p.label(use_lang) for p in pipeline.db.pokemon],
            "moves": [m.label(use_lang) for m in pipeline.db.moves],
            "items": [i.label(use_lang) for i in pipeline.db.items],
            "abilities": [a.label(use_lang) for a in pipeline.db.abilities],
        }

    @app.post("/api/settings/language")
    async def set_language_endpoint(req: LanguageRequest) -> dict[str, Any]:
        return pipeline.set_language(req.lang)

    @app.get("/api/catalog/health")
    async def get_catalog_health(serial: str | None = None) -> dict[str, Any]:
        meta = read_catalog_meta()
        device_ver = get_installed_game_version(serial=serial)
        recorded_ver = meta.get("game_version")
        version_changed = bool(
            device_ver
            and (
                not recorded_ver
                or device_ver.get("version_name") != recorded_ver.get("version_name")
                or device_ver.get("version_code") != recorded_ver.get("version_code")
            )
        )
        return {
            "catalog_meta": meta,
            "device_game_version": device_ver,
            "version_changed": version_changed,
            "unmapped_ids": pipeline.meta.find_unmapped_ids(),
        }

    @app.post("/api/catalog/update")
    async def update_catalog_endpoint(serial: str | None = None) -> dict[str, Any]:
        device_ver = get_installed_game_version(serial=serial)
        try:
            counts = build_structured_catalog("data/catalog", game_version=device_ver)
            reloaded = pipeline.reload_catalog()
            return {"counts": counts, "reloaded": reloaded, "game_version": device_ver}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/catalog/ack_version")
    async def ack_game_version(serial: str | None = None) -> dict[str, Any]:
        device_ver = get_installed_game_version(serial=serial)
        if not device_ver:
            raise HTTPException(status_code=400, detail="未檢測到已連接手機上的遊戲版本")
        meta = save_catalog_game_version(device_ver)
        pipeline.reload_catalog()
        return {"catalog_meta": meta}

    @app.post("/api/capture/start")
    async def start_capture(req: StartCaptureRequest) -> dict[str, Any]:
        if req.mode == "adb":
            pipeline.start_adb(
                serial=req.serial,
                size=req.size,
                fps=req.fps,
                enable_live_subtitle_ocr=req.enable_live_subtitle_ocr,
            )
        elif req.mode == "window":
            pipeline.start_window(fps=req.fps)
        elif req.mode == "replay":
            if not req.replay_path:
                raise HTTPException(status_code=400, detail="replay_path is required")
            pipeline.start_replay(req.replay_path, fps=req.fps, blocking=False)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported mode: {req.mode}")
        return pipeline.snapshot()

    @app.post("/api/capture/stop")
    async def stop_capture() -> dict[str, Any]:
        return pipeline.stop()

    @app.post("/api/session/reset")
    async def reset_session() -> dict[str, Any]:
        return pipeline.reset_session()

    @app.post("/api/session/manual")
    async def add_manual(req: ManualEventRequest) -> dict[str, Any]:
        ev = pipeline.tracker.record_manual_event(
            side=req.side,
            actor=req.actor,
            move=req.move,
            item=req.item,
            ability=req.ability,
            note=req.note,
        )
        pipeline.storage.save(pipeline.tracker.session)
        pipeline._notify()
        return {"event": ev.model_dump(), "snapshot": pipeline.snapshot()}

    @app.post("/api/meta/sync")
    async def sync_meta(serial: str | None = None) -> dict[str, Any]:
        try:
            synced = sync_pdetail_from_device(pipeline.meta.cache_dir, serial=serial)
            count = pipeline.meta.reload()
            pipeline._notify()
            return {"synced_files": [p.name for p in synced], "entry_count": count}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/sessions")
    async def list_sessions() -> list[dict[str, Any]]:
        return pipeline.storage.list_sessions()

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        sess = pipeline.storage.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return sess.model_dump()

    @app.get("/api/sessions/{session_id}/markdown", response_class=PlainTextResponse)
    async def get_session_markdown(session_id: str) -> str:
        sess = pipeline.storage.get_session(session_id)
        if sess is None:
            if session_id == pipeline.tracker.session.session_id:
                sess = pipeline.tracker.session
            else:
                raise HTTPException(status_code=404, detail="Session not found")
        return export_session_markdown(sess)

    @app.post("/api/calc/damage")
    async def calc_damage_endpoint(req: DamageCalcRequest) -> dict[str, Any]:
        atk_entry, _ = pipeline.db.match_pokemon(req.attacker)
        def_entry, _ = pipeline.db.match_pokemon(req.defender)
        mv_entry, _ = pipeline.db.match_move(req.move)
        if not atk_entry or not def_entry or not mv_entry:
            raise HTTPException(status_code=400, detail="無法匹配指定的寶可夢或招式名稱")
        off_base = atk_entry.base_stats["atk"] if mv_entry.category == "physical" else atk_entry.base_stats["spa"]
        def_base = def_entry.base_stats["def"] if mv_entry.category == "physical" else def_entry.base_stats["spd"]
        res = calculate_damage(
            move_name=mv_entry.zh_hant,
            move_type=mv_entry.type,
            move_category=mv_entry.category,
            move_power=mv_entry.power,
            attacker_types=atk_entry.types,
            attacker_base_offense=off_base,
            defender_types=def_entry.types,
            defender_base_hp=def_entry.base_stats["hp"],
            defender_base_defense=def_base,
            attacker_ev=req.attacker_ev,
            attacker_nature=req.attacker_nature,
            defender_hp_ev=req.defender_hp_ev,
            defender_def_ev=req.defender_def_ev,
            defender_hp_override=req.defender_hp_override,
            item_mult=req.item_mult,
            is_crit=req.is_crit,
        )
        out: dict[str, Any] = {"result": res.to_dict()}
        if req.observed_damage is not None and req.observed_damage > 0:
            out["reverse_inference"] = reverse_infer_offense(
                observed_damage=req.observed_damage,
                move_name=mv_entry.zh_hant,
                move_type=mv_entry.type,
                move_category=mv_entry.category,
                move_power=mv_entry.power,
                attacker_types=atk_entry.types,
                attacker_base_offense=off_base,
                defender_types=def_entry.types,
                defender_base_hp=def_entry.base_stats["hp"],
                defender_base_defense=def_base,
                defender_hp_override=req.defender_hp_override,
                is_crit=req.is_crit,
            )
        return out

    @app.get("/api/roi")
    async def get_roi() -> dict[str, Any]:
        return pipeline.profile.to_dict()

    @app.post("/api/roi")
    async def update_roi(payload: dict[str, Any]) -> dict[str, Any]:
        new_profile = RoiProfile(
            name=payload.get("name", pipeline.profile.name),
            description=payload.get("description", pipeline.profile.description),
            format=payload.get("format", pipeline.profile.format),
            language=payload.get("language", pipeline.profile.language),
            aspect_ratio=float(payload.get("aspect_ratio", pipeline.profile.aspect_ratio)),
            rois=dict(payload.get("rois", pipeline.profile.rois)),
        )
        save_roi_profile(new_profile, pipeline.roi_path)
        pipeline.reload_profile(new_profile)
        return {"saved_to": str(pipeline.roi_path), "profile": new_profile.to_dict()}

    @app.post("/api/roi/preview")
    async def preview_roi(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        return _inspect_image_with_profile(img, pipeline)

    @app.post("/api/roi/grab_adb")
    async def grab_adb_for_roi(serial: str | None = None) -> dict[str, Any]:
        try:
            img = capture_single_screenshot(serial=serial)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        res = _inspect_image_with_profile(img, pipeline)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            res["image_data_url"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        return res

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        ws_clients.add(websocket)
        try:
            await websocket.send_json(pipeline.snapshot())
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            ws_clients.discard(websocket)
        except Exception:
            ws_clients.discard(websocket)

    return app


def _inspect_image_with_profile(img: np.ndarray, pipeline: BattlePipeline) -> dict[str, Any]:
    obs = pipeline.parser.parse_frame(img, timestamp_s=0.0, frame_index=0)
    opp_hp = estimate_hp_percent(crop_norm(img, pipeline.profile.get_box("opponent_hp_bar")))
    pl_hp = estimate_hp_percent(crop_norm(img, pipeline.profile.get_box("player_hp_bar")))
    return {
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "scene": obs.scene.value,
        "opponent_active": obs.opponent_active_name,
        "opponent_hp_pct": obs.opponent_hp_pct if obs.opponent_hp_pct is not None else opp_hp,
        "player_active": obs.player_active_name,
        "player_hp": f"{obs.player_hp_current}/{obs.player_hp_max}" if obs.player_hp_current is not None else f"{pl_hp}%",
        "player_moves": [{"name": m.name, "pp": f"{m.pp_current}/{m.pp_max}"} for m in obs.player_moves],
        "subtitle": obs.subtitle_text,
        "history_turn": obs.history_turn,
        "history_entries": [
            {"side": e.side, "tag": e.tag, "text": e.text, "highlight": e.is_highlight}
            for e in obs.history_new_entries
        ],
        "frame_ms": round(obs.frame_ms, 1),
        "ocr_ms": round(obs.ocr_ms, 1),
    }


app = create_app()
