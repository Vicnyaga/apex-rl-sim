"""FastAPI + WebSocket backend for ApexRLSim WebGL 3D & Telemetry Studio GUI."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from apex_sim.env.racing_env import ApexRacingEnv, ApexVecRacingEnv
from apex_sim.env.rewards import RewardConfig
from apex_sim.env.telemetry import ACTOR_STACKED_DIM, CRITIC_OBS_DIM
from apex_sim.export.onnx_exporter import export_policy
from apex_sim.rl.curriculum import MasteryCurriculumManager
from apex_sim.rl.networks import TransferableActor
from apex_sim.rl.replay_buffer import AsymmetricReplayBuffer, ExpertDemoBuffer
from apex_sim.rl.sac_trainer import AsymmetricSACTrainer

STATIC_DIR = Path(__file__).parent / "static"


class StageSelectRequest(BaseModel):
    car_class: str
    track_id: str


class ModeRequest(BaseModel):
    mode: str  # "spectate" | "human_drive" | "live_takeover" | "turbo_train"


class RewardWeightsRequest(BaseModel):
    weights: dict[str, float]


class BCPretrainRequest(BaseModel):
    epochs: int = 20
    batch_size: int = 128


class TurboConfigRequest(BaseModel):
    num_envs: int = 64
    checkpoint_every: int = 250


class SimulationSession:
    """Thread-safe shared simulation, RL training, and human-demo capture state."""

    def __init__(
        self,
        assets_dir: str | Path = "assets",
        checkpoints_dir: str | Path = "checkpoints",
        demos_dir: str | Path = "human_demos",
        logs_dir: str | Path = "telemetry_logs",
        trainer: AsymmetricSACTrainer | None = None,
        curriculum: MasteryCurriculumManager | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.demos_dir = Path(demos_dir)
        self.logs_dir = Path(logs_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.demos_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.reward_cfg = RewardConfig()
        self.env = ApexRacingEnv(
            track_id="track_01",
            car_class="gr4",
            assets_dir=self.assets_dir,
            reward_cfg=self.reward_cfg,
        )
        self.trainer = trainer or AsymmetricSACTrainer(device=self.device)
        self.curriculum = curriculum or MasteryCurriculumManager(
            tracks_dir=self.assets_dir / "tracks",
            car_specs_path=self.assets_dir / "cars/car_specs.json",
            state_path=self.logs_dir / "curriculum_state.json",
        )
        self.expert_buffer = ExpertDemoBuffer(device=self.device)
        self.expert_buffer.load_dir(self.demos_dir)

        self.lock = threading.Lock()
        self._actor_sync_lock = threading.Lock()
        self.gui_actor = TransferableActor(ACTOR_STACKED_DIM, 3).to("cpu").eval()
        self.sync_gui_actor_from(self.trainer.actor)
        self.mode = "spectate"  # spectate | human_drive | live_takeover | turbo_train
        self.turbo_running = False
        self._turbo_stop = threading.Event()
        self._turbo_thread: threading.Thread | None = None
        self.last_train_metrics: dict[str, float] = {}

        # Live interactive state
        self.human_input: dict[str, Any] = {
            "steer": 0.0,
            "throttle": 0.0,
            "brake": 0.0,
            "shift": 0,
            "takeover": False,
        }
        self.recording = False
        self._rec_buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool]] = []

        self.obs, self.last_info = self.env.reset()
        self.last_rewards = {k: 0.0 for k in ("progress", "on_track", "trailbraking", "off_track", "slow_pace", "oversteer", "understeer", "corner_cut")}
        self.last_rewards["total"] = 0.0

    def sync_gui_actor_from(self, actor: TransferableActor) -> None:
        """Copy policy weights to a dedicated CPU shadow actor for zero-contention GUI playback."""
        cpu_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        with self._actor_sync_lock:
            self.gui_actor.load_state_dict(cpu_sd)

    def publish_training_update(
        self,
        metrics: dict[str, float] | None = None,
        car_class: str | None = None,
        track_id: str | None = None,
        sync_weights: bool = True,
        running: bool = True,
    ) -> None:
        """Publish progress from an external training loop (e.g., Colab Block 5) to the live GUI."""
        self.turbo_running = running
        if metrics is not None:
            self.last_train_metrics = dict(metrics)
        if sync_weights:
            self.sync_gui_actor_from(self.trainer.actor)
        if car_class and track_id and (self.env.car_class != car_class or self.env.track_id != track_id):
            if self.mode in {"spectate", "turbo_train"}:
                self.set_stage(car_class, track_id)

    def set_stage(self, car_class: str, track_id: str) -> None:
        with self.lock:
            self.env.set_stage(track_id=track_id, car_class=car_class)
            self.obs, self.last_info = self.env.reset()

    def set_mode(self, mode: str) -> None:
        valid = {"spectate", "human_drive", "live_takeover", "turbo_train"}
        if mode not in valid:
            raise ValueError(f"Invalid mode: {mode}")
        if mode in {"human_drive", "live_takeover", "spectate"} and self.turbo_running:
            self.pause_turbo_training()
        with self.lock:
            self.mode = mode
        if mode == "turbo_train" and not self.turbo_running:
            self.start_turbo_training()

    def reset_car(self) -> None:
        with self.lock:
            self.obs, self.last_info = self.env.reset()

    def toggle_recording(self, active: bool | None = None) -> Path | None:
        saved_path = None
        with self.lock:
            target = (not self.recording) if active is None else bool(active)
            if self.recording and not target and self._rec_buf:
                saved_path = self._flush_recording_locked()
            self.recording = target
        return saved_path

    def save_recording_now(self) -> Path | None:
        with self.lock:
            if not self._rec_buf:
                return None
            return self._flush_recording_locked()

    def _flush_recording_locked(self) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = self.demos_dir / f"{self.env.car_class}_{self.env.track_id}_{ts}.npz"
        a_obs = np.stack([x[0] for x in self._rec_buf])
        c_obs = np.stack([x[1] for x in self._rec_buf])
        acts = np.stack([x[2] for x in self._rec_buf])
        rews = np.array([x[3] for x in self._rec_buf], dtype=np.float32)
        na_obs = np.stack([x[4] for x in self._rec_buf])
        nc_obs = np.stack([x[5] for x in self._rec_buf])
        dones = np.array([float(x[6]) for x in self._rec_buf], dtype=np.float32)

        ExpertDemoBuffer.save_episode_npz(
            out_path,
            a_obs,
            c_obs,
            acts,
            rews,
            na_obs,
            nc_obs,
            dones,
            metadata={"car_class": self.env.car_class, "track_id": self.env.track_id, "mode": self.mode},
        )
        self.expert_buffer.add_arrays(a_obs, c_obs, acts, rews, na_obs, nc_obs, dones)
        self._rec_buf.clear()
        return out_path

    def step_interactive(self) -> dict[str, Any]:
        with self.lock:
            prev_obs = self.obs
            shift_cmd = int(self.human_input.get("shift", 0))
            self.human_input["shift"] = 0

            is_human = (self.mode == "human_drive") or (
                self.mode == "live_takeover" and bool(self.human_input.get("takeover", False))
            )
            if is_human:
                action = np.array(
                    [
                        float(self.human_input.get("steer", 0.0)),
                        float(self.human_input.get("throttle", 0.0)),
                        float(self.human_input.get("brake", 0.0)),
                    ],
                    dtype=np.float32,
                )
            else:
                with self._actor_sync_lock:
                    obs_t = torch.from_numpy(prev_obs["actor"]).float().unsqueeze(0)
                    with torch.no_grad():
                        action = self.gui_actor.deterministic_action(obs_t).squeeze(0).numpy()

            next_obs, rew, term, trunc, info = self.env.step(action, shift_cmd=shift_cmd)
            done = bool(term or trunc)

            if self.recording and (is_human or self.mode == "human_drive"):
                self._rec_buf.append(
                    (
                        prev_obs["actor"],
                        prev_obs["critic"],
                        action,
                        float(rew),
                        next_obs["actor"],
                        next_obs["critic"],
                        done,
                    )
                )

            if info.get("lap_completed") and info.get("lap_valid") and info.get("lap_time_s"):
                if is_human:
                    self.curriculum.set_human_pb(self.env.car_class, self.env.track_id, float(info["lap_time_s"]))

            if done:
                next_obs, _ = self.env.reset()
                if self.recording and self._rec_buf:
                    self._flush_recording_locked()

            self.obs = next_obs
            self.last_info = info
            r_dict = dict(info.get("rewards", {}))
            r_dict["total"] = float(rew)
            self.last_rewards = r_dict
            return self.build_telemetry_packet_locked()

    def build_telemetry_packet_locked(self) -> dict[str, Any]:
        frame = self.last_info["frame"]
        stage_idx = next(
            (
                s.stage_idx
                for s in self.curriculum.stages
                if s.car_class == self.env.car_class and s.track_id == self.env.track_id
            ),
            0,
        )
        off_pct = self.env.off_track_steps / max(1, self.env.step_count)
        return {
            "mode": self.mode,
            "stage": {
                "stage_idx": stage_idx,
                "car_class": self.env.car_class,
                "track_id": self.env.track_id,
                "track_name": self.env.track.data.name,
            },
            "pose": {
                "x": frame.x,
                "y": frame.y,
                "z": frame.z,
                "yaw": frame.yaw,
                "pitch": frame.pitch,
                "roll": frame.roll,
                "steer_angle": frame.steer_angle,
                "wheel_spin": frame.wheel_spin_angle.tolist(),
            },
            "telemetry": frame.to_dict(),
            "lidar": frame.lidar.tolist(),
            "lookahead": frame.lookahead.tolist(),
            "rewards": self.last_rewards,
            "timing": {
                "lap": self.env.completed_laps + 1,
                "lap_time_s": float(self.env.lap_time_s),
                "best_lap_s": self.env.best_lap_time_s,
                "par_time_s": float(self.env.par_time_s),
                "lap_valid": bool(self.env.lap_valid),
                "corner_cuts": int(self.env.corner_cuts_in_lap),
                "off_track_pct": float(off_pct),
                "delta_par_s": float((self.env.best_lap_time_s - self.env.par_time_s) if self.env.best_lap_time_s else 0.0),
            },
            "training": {
                "running": self.turbo_running,
                "total_updates": self.trainer.total_updates,
                "mastered_count": sum(1 for s in self.curriculum.stages if s.status == "mastered"),
                "expert_transitions": len(self.expert_buffer),
                "recording": self.recording,
                "last_metrics": self.last_train_metrics,
            },
        }

    def start_turbo_training(self, num_envs: int = 64, checkpoint_every: int = 250) -> None:
        if self.turbo_running:
            return
        self._turbo_stop.clear()
        self.turbo_running = True

        def _worker() -> None:
            vec = ApexVecRacingEnv(
                assets_dir=self.assets_dir,
                num_envs=num_envs,
                device=self.device,
                reward_cfg=self.reward_cfg,
            )
            rb = AsymmetricReplayBuffer(
                capacity=250_000,
                actor_obs_dim=ACTOR_STACKED_DIM,
                critic_obs_dim=CRITIC_OBS_DIM,
                device=self.device,
            )
            assigns = self.curriculum.sample_worker_assignments(num_envs)
            vec.set_assignments(
                [(s.car_class, s.track_id) for s in assigns],
                dr_scale=0.06 if self.curriculum.should_enable_domain_randomization() else 0.0,
            )
            a_obs, c_obs = vec.reset_envs()
            step_n = 0
            while not self._turbo_stop.is_set():
                acts = self.trainer.select_action(a_obs, deterministic=False)
                na, nc, rews, dones, info = vec.step(acts)
                rb.add_batch(a_obs, c_obs, acts, rews, info["next_actor"], info["next_critic"], dones)
                a_obs, c_obs = na, nc
                step_n += 1

                if len(rb) >= 512:
                    exp_ratio = 0.15 if len(self.expert_buffer) > 0 else 0.0
                    metrics = self.trainer.update(rb, expert_buffer=self.expert_buffer, expert_ratio=exp_ratio, batch_size=256)
                    self.last_train_metrics = metrics
                    if step_n % 10 == 0:
                        self.sync_gui_actor_from(self.trainer.actor)
                if step_n % checkpoint_every == 0:
                    self.trainer.save_checkpoint(
                        self.checkpoints_dir / "latest.pt",
                        {"stage_idx": self.curriculum.current_stage_idx},
                    )
                time.sleep(0.005)
            self.turbo_running = False

        self._turbo_thread = threading.Thread(target=_worker, daemon=True)
        self._turbo_thread.start()

    def pause_turbo_training(self) -> None:
        self._turbo_stop.set()
        if self._turbo_thread is not None and self._turbo_thread.is_alive():
            self._turbo_thread.join(timeout=3.0)
        self.turbo_running = False


def create_app(
    assets_dir: str | Path = "assets",
    checkpoints_dir: str | Path = "checkpoints",
    demos_dir: str | Path = "human_demos",
    logs_dir: str | Path = "telemetry_logs",
    trainer: AsymmetricSACTrainer | None = None,
    curriculum: MasteryCurriculumManager | None = None,
) -> FastAPI:
    """Build the FastAPI application for ApexRLSim Telemetry Studio."""
    session = SimulationSession(
        assets_dir=assets_dir,
        checkpoints_dir=checkpoints_dir,
        demos_dir=demos_dir,
        logs_dir=logs_dir,
        trainer=trainer,
        curriculum=curriculum,
    )
    app = FastAPI(title="ApexRLSim Telemetry Studio")
    app.state.session = session

    app.mount("/assets", StaticFiles(directory=str(Path(assets_dir).resolve())), name="assets")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR.resolve())), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        with session.lock:
            pkt = session.build_telemetry_packet_locked()
        return {
            "status": "ok",
            "device": session.device,
            "mode": session.mode,
            "turbo_running": session.turbo_running,
            "snapshot": pkt,
        }

    @app.get("/api/tracks")
    async def api_tracks() -> list[dict[str, Any]]:
        tracks = []
        for idx in range(1, 11):
            tid = f"track_{idx:02d}"
            p = session.assets_dir / f"tracks/{tid}_data.json"
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                tracks.append(
                    {
                        "track_id": raw["track_id"],
                        "name": raw["name"],
                        "difficulty": raw["difficulty"],
                        "length_m": raw["length_m"],
                        "num_corners": raw["num_corners"],
                        "is_figure8": raw["is_figure8"],
                        "is_street": raw["is_street"],
                        "description": raw.get("description", ""),
                        "glb_url": f"/assets/tracks/{tid}.glb",
                    }
                )
        return tracks

    @app.get("/api/cars")
    async def api_cars() -> dict[str, Any]:
        raw = json.loads((session.assets_dir / "cars/car_specs.json").read_text(encoding="utf-8"))
        for k in raw:
            raw[k]["glb_url"] = f"/assets/cars/{k}.glb"
        return raw

    @app.get("/api/curriculum")
    async def api_curriculum() -> dict[str, Any]:
        return session.curriculum.get_matrix_status()

    @app.post("/api/stage")
    async def api_stage(req: StageSelectRequest) -> dict[str, Any]:
        session.set_stage(req.car_class, req.track_id)
        return {"ok": True, "car_class": req.car_class, "track_id": req.track_id}

    @app.post("/api/mode")
    async def api_mode(req: ModeRequest) -> dict[str, Any]:
        try:
            session.set_mode(req.mode)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return {"ok": True, "mode": session.mode, "turbo_running": session.turbo_running}

    @app.post("/api/reset")
    async def api_reset() -> dict[str, Any]:
        session.reset_car()
        return {"ok": True}

    @app.post("/api/rewards")
    async def api_rewards(req: RewardWeightsRequest) -> dict[str, Any]:
        with session.lock:
            for k, v in req.weights.items():
                if hasattr(session.reward_cfg, k):
                    setattr(session.reward_cfg, k, float(v))
        return {"ok": True, "weights": session.reward_cfg.to_dict()}

    @app.post("/api/train/start")
    async def api_train_start(req: TurboConfigRequest | None = None) -> dict[str, Any]:
        cfg = req or TurboConfigRequest()
        session.start_turbo_training(num_envs=cfg.num_envs, checkpoint_every=cfg.checkpoint_every)
        return {"ok": True, "turbo_running": session.turbo_running}

    @app.post("/api/train/pause")
    async def api_train_pause() -> dict[str, Any]:
        session.pause_turbo_training()
        return {"ok": True, "turbo_running": session.turbo_running}

    @app.post("/api/train/bc")
    async def api_train_bc(req: BCPretrainRequest | None = None) -> dict[str, Any]:
        cfg = req or BCPretrainRequest()
        with session.lock:
            stats = session.trainer.pretrain_bc(session.expert_buffer, epochs=cfg.epochs, batch_size=cfg.batch_size)
        return {"ok": True, "stats": stats, "expert_transitions": len(session.expert_buffer)}

    @app.post("/api/export/onnx")
    async def api_export_onnx() -> dict[str, Any]:
        with session.lock:
            paths = export_policy(
                session.trainer.actor,
                session.checkpoints_dir / "exported_policy",
                metadata={"stage_idx": session.curriculum.current_stage_idx},
            )
        return {"ok": True, "files": {k: str(v) for k, v in paths.items()}}

    @app.post("/api/demos/save")
    async def api_demos_save() -> dict[str, Any]:
        saved = session.save_recording_now()
        return {"ok": True, "saved": str(saved) if saved else None, "expert_transitions": len(session.expert_buffer)}

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        try:
            with session.lock:
                initial_pkt = session.build_telemetry_packet_locked()
            await ws.send_json(initial_pkt)

            while True:
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=0.02)
                    if isinstance(msg, dict):
                        if msg.get("reset"):
                            session.reset_car()
                        if "record" in msg:
                            session.toggle_recording(bool(msg["record"]))
                        with session.lock:
                            for k in ("steer", "throttle", "brake", "shift", "takeover"):
                                if k in msg:
                                    session.human_input[k] = msg[k]
                except asyncio.TimeoutError:
                    pass

                pkt = await asyncio.to_thread(session.step_interactive)
                await ws.send_json(pkt)
                await asyncio.sleep(0.005)
        except WebSocketDisconnect:
            session.save_recording_now()
        except Exception:
            session.save_recording_now()

    return app
