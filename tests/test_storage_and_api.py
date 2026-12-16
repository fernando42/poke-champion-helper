"""Integration tests for SQLite BattleStorage and FastAPI Web/REST server."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from poke_helper.state.battle_tracker import BattleTracker
from poke_helper.state.storage import BattleStorage, export_session_markdown
from poke_helper.ui.server import create_app


def test_storage_roundtrip_and_markdown(tmp_path: Path):
    storage = BattleStorage(db_path=tmp_path / "test.db")
    tracker = BattleTracker(session_id="sess_001")
    tracker.record_manual_event(side="opponent", actor="西獅海壬", move="月亮之力", item="突擊背心")
    storage.save(tracker.finish())

    rows = storage.list_sessions()
    assert len(rows) == 1
    assert rows[0]["session_id"] == "sess_001"

    loaded = storage.get_session("sess_001")
    assert loaded is not None
    assert "西獅海壬" in loaded.opponent_team
    md = export_session_markdown(loaded)
    assert "西獅海壬" in md and "月亮之力" in md


def test_fastapi_endpoints(tmp_path: Path):
    app = create_app(db_path=tmp_path / "api.db", meta_dir=tmp_path / "meta")
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200 and "Pokémon Champions" in r.text

        st = client.get("/api/status").json()
        assert st["running"] is False
        assert "session" in st and "metrics" in st

        cat = client.get("/api/catalog").json()
        assert "烈咬陸鯊" in cat["pokemon"]

        man = client.post(
            "/api/session/manual",
            json={"side": "opponent", "actor": "暴飛龍", "move": "捨身衝撞", "item": "暴飛龍進化石"},
        )
        assert man.status_code == 200
        assert "暴飛龍" in man.json()["snapshot"]["session"]["opponent_team"]

        dmg = client.post(
            "/api/calc/damage",
            json={
                "attacker": "西獅海壬",
                "move": "月亮之力",
                "defender": "貓鼬斬",
                "defender_hp_override": 167,
                "observed_damage": 160,
                "is_crit": True,
            },
        )
        assert dmg.status_code == 200
        assert "result" in dmg.json() and "reverse_inference" in dmg.json()

        sessions = client.get("/api/sessions").json()
        assert len(sessions) == 1
        sid = sessions[0]["session_id"]
        md = client.get(f"/api/sessions/{sid}/markdown")
        assert md.status_code == 200 and "暴飛龍" in md.text

        roi = client.get("/api/roi").json()
        assert roi["format"] in ("auto", "singles", "doubles")

        health = client.get("/api/catalog/health").json()
        assert "catalog_meta" in health and "unmapped_ids" in health
