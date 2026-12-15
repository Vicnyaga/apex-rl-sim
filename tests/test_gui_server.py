"""FastAPI + WebSocket GUI server tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from apex_sim.gui.server import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_gui_rest_endpoints_and_websocket_demo_save(tmp_path: Path) -> None:
    tracks_dir = ROOT / "assets/tracks"
    if not (tracks_dir / "track_10_data.json").exists():
        from blender_gen.track_blueprints import generate_all_track_data
        generate_all_track_data(tracks_dir)

    demos_dir = tmp_path / "demos"
    app = create_app(
        assets_dir=ROOT / "assets",
        checkpoints_dir=tmp_path / "ckpts",
        demos_dir=demos_dir,
        logs_dir=tmp_path / "logs",
    )
    client = TestClient(app)

    assert client.get("/").status_code == 200
    status = client.get("/api/status").json()
    assert status["status"] == "ok"

    tracks = client.get("/api/tracks").json()
    assert len(tracks) == 10

    cars = client.get("/api/cars").json()
    assert set(cars.keys()) == {"gr4", "gr3", "gr1"}

    curr = client.get("/api/curriculum").json()
    assert curr["total_stages"] == 30

    # Modal pause-to-drive transition
    assert client.post("/api/mode", json={"mode": "human_drive"}).json()["mode"] == "human_drive"

    # WebSocket telemetry stream + human input + demo recording save
    with client.websocket_connect("/ws/telemetry") as ws:
        pkt0 = ws.receive_json()
        assert "pose" in pkt0 and "telemetry" in pkt0 and "rewards" in pkt0 and "timing" in pkt0
        assert len([v for v in pkt0["telemetry"].values() if isinstance(v, (int, float))]) >= 75
        assert set(pkt0["rewards"].keys()) >= {
            "progress", "on_track", "trailbraking", "off_track", "slow_pace", "oversteer", "understeer", "corner_cut", "total"
        }

        ws.send_json({"steer": 0.1, "throttle": 0.8, "brake": 0.0, "record": True})
        _ = ws.receive_json()
        ws.send_json({"steer": -0.1, "throttle": 0.9, "brake": 0.0, "record": True})
        _ = ws.receive_json()
        ws.send_json({"steer": 0.0, "throttle": 0.5, "brake": 0.0, "record": False})
        _ = ws.receive_json()

    saved_npz = list(demos_dir.glob("*.npz"))
    assert len(saved_npz) >= 1


def test_gui_streams_live_feed_during_concurrent_training(tmp_path: Path) -> None:
    import threading
    import time

    app = create_app(
        assets_dir=ROOT / "assets",
        checkpoints_dir=tmp_path / "ckpts",
        demos_dir=tmp_path / "demos",
        logs_dir=tmp_path / "logs",
    )
    session = app.state.session
    stop_evt = threading.Event()

    def _sim_block5() -> None:
        step = 0
        while not stop_evt.is_set():
            step += 1
            session.trainer.total_updates = step
            session.publish_training_update(
                metrics={"q_mean": float(step), "critic_loss": 0.1},
                car_class="gr4",
                track_id="track_01",
                sync_weights=(step % 2 == 0),
                running=True,
            )
            time.sleep(0.01)

    t = threading.Thread(target=_sim_block5, daemon=True)
    t.start()
    try:
        client = TestClient(app)
        with client.websocket_connect("/ws/telemetry") as ws:
            saw_running = False
            saw_updates = False
            for _ in range(10):
                pkt = ws.receive_json()
                if pkt["training"]["running"]:
                    saw_running = True
                if pkt["training"]["total_updates"] > 0:
                    saw_updates = True
                if saw_running and saw_updates:
                    break
            assert saw_running and saw_updates
    finally:
        stop_evt.set()
        t.join(timeout=2.0)

