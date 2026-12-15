"""Tests for Asymmetric SAC, BC warm-start, checkpoints, 3x10 mastery curriculum, and smoke run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from apex_sim.env.racing_env import ApexVecRacingEnv
from apex_sim.env.telemetry import ACTOR_STACKED_DIM, CRITIC_OBS_DIM
from apex_sim.rl.curriculum import MasteryCurriculumManager
from apex_sim.rl.replay_buffer import AsymmetricReplayBuffer, ExpertDemoBuffer
from apex_sim.rl.sac_trainer import AsymmetricSACTrainer

ROOT = Path(__file__).resolve().parents[1]


def test_sac_update_bc_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    trainer = AsymmetricSACTrainer(device="cpu")
    rb = AsymmetricReplayBuffer(capacity=1000, device="cpu")
    exp = ExpertDemoBuffer(device="cpu")

    rng = np.random.default_rng(7)
    n = 128
    a_obs = rng.normal(0.0, 0.3, size=(n, ACTOR_STACKED_DIM)).astype(np.float32)
    c_obs = rng.normal(0.0, 0.3, size=(n, CRITIC_OBS_DIM)).astype(np.float32)
    # Synthetic deterministic policy target
    acts = np.column_stack(
        [
            np.tanh(a_obs[:, 0]),
            0.5 * (np.tanh(a_obs[:, 1]) + 1.0),
            0.5 * (np.tanh(a_obs[:, 2]) + 1.0),
        ]
    ).astype(np.float32)
    rews = rng.normal(0.5, 0.2, size=(n, 1)).astype(np.float32)
    na_obs = rng.normal(0.0, 0.3, size=(n, ACTOR_STACKED_DIM)).astype(np.float32)
    nc_obs = rng.normal(0.0, 0.3, size=(n, CRITIC_OBS_DIM)).astype(np.float32)
    dones = np.zeros((n, 1), dtype=np.float32)

    rb.add_batch(a_obs, c_obs, acts, rews, na_obs, nc_obs, dones)
    npz_path = ExpertDemoBuffer.save_episode_npz(
        tmp_path / "demos/demo1.npz", a_obs, c_obs, acts, rews, na_obs, nc_obs, dones, {"car": "gr4"}
    )
    assert npz_path.exists()
    loaded_files = exp.load_dir(tmp_path / "demos")
    assert loaded_files == 1 and len(exp) == n

    bc_stats = trainer.pretrain_bc(exp, epochs=15, batch_size=64)
    assert bc_stats["bc_loss_end"] < bc_stats["bc_loss_start"] * 0.5

    sac_stats = trainer.update(rb, expert_buffer=exp, expert_ratio=0.25, batch_size=64)
    assert all(np.isfinite(v) for v in sac_stats.values())

    ckpt = trainer.save_checkpoint(tmp_path / "ckpt.pt", {"stage": 0})
    probe = a_obs[:4]
    act_before = trainer.select_action(probe, deterministic=True)

    trainer2 = AsymmetricSACTrainer(device="cpu")
    meta = trainer2.load_checkpoint(ckpt)
    assert meta["stage"] == 0
    act_after = trainer2.select_action(probe, deterministic=True)
    assert np.allclose(act_before, act_after, atol=1e-6)


def test_curriculum_3x10_gating_and_rehearsal(tmp_path: Path) -> None:
    # Assumes track_01..10_data.json already generated in assets/tracks (or generated in test_tracks)
    tracks_dir = ROOT / "assets/tracks"
    if not (tracks_dir / "track_10_data.json").exists():
        from blender_gen.track_blueprints import generate_all_track_data
        generate_all_track_data(tracks_dir)

    mgr = MasteryCurriculumManager(
        tracks_dir=tracks_dir,
        car_specs_path=ROOT / "assets/cars/car_specs.json",
        state_path=tmp_path / "curriculum_state.json",
    )
    assert len(mgr.stages) == 30
    assert mgr.stages[0].car_class == "gr4" and mgr.stages[0].track_id == "track_01"
    assert mgr.stages[9].car_class == "gr4" and mgr.stages[9].track_id == "track_10"
    assert mgr.stages[10].car_class == "gr3" and mgr.stages[10].track_id == "track_01"
    assert mgr.stages[29].car_class == "gr1" and mgr.stages[29].track_id == "track_10"

    # Corner cut must block mastery
    par0 = mgr.stages[0].par_time_s
    assert not mgr.record_eval_lap(0, {
        "lap_valid": False, "corner_cuts": 1, "off_track_pct": 0.0,
        "lap_time_s": par0 * 0.99, "mean_oversteer": 0.01, "mean_understeer": 0.01, "trailbrake_score": 0.2,
    })

    # 3 clean laps master stage 0 and unlock stage 1
    clean = {
        "lap_valid": True, "corner_cuts": 0, "off_track_pct": 0.001,
        "lap_time_s": par0 * 1.01, "mean_oversteer": 0.02, "mean_understeer": 0.02, "trailbrake_score": 0.5,
    }
    assert not mgr.record_eval_lap(0, clean)
    assert not mgr.record_eval_lap(0, clean)
    assert mgr.record_eval_lap(0, clean)
    assert mgr.stages[0].status == "mastered"
    assert mgr.current_stage_idx == 1
    assert mgr.stages[1].status == "training"

    # Rehearsal scheduling puts ~20% workers on mastered stage 0
    assign = mgr.sample_worker_assignments(num_envs=10, rehearsal_fraction=0.20)
    assert sum(1 for a in assign if a.stage_idx == 0) == 2
    assert sum(1 for a in assign if a.stage_idx == 1) == 8

    # Advance gr4 track_10 -> gr3 track_01 requires 2 clean laps on track_10
    par9 = mgr.stages[9].par_time_s
    mgr.current_stage_idx = 9
    clean10 = {**clean, "lap_time_s": par9 * 1.01}
    assert not mgr.record_eval_lap(9, clean10)
    assert mgr.record_eval_lap(9, clean10)
    assert mgr.stages[9].status == "mastered"
    assert mgr.current_stage_idx == 10
    assert mgr.current_stage.car_class == "gr3" and mgr.current_stage.track_id == "track_01"


def test_short_end_to_end_smoke_training() -> None:
    tracks_dir = ROOT / "assets/tracks"
    if not (tracks_dir / "track_01_data.json").exists():
        from blender_gen.track_blueprints import generate_all_track_data
        generate_all_track_data(tracks_dir)

    vec = ApexVecRacingEnv(assets_dir=ROOT / "assets", num_envs=8, device="cpu")
    trainer = AsymmetricSACTrainer(device="cpu")
    rb = AsymmetricReplayBuffer(capacity=1000, device="cpu")

    a_obs, c_obs = vec.reset_envs()
    for _ in range(16):
        acts = trainer.select_action(a_obs, deterministic=False)
        na, nc, rews, dones, info = vec.step(acts)
        rb.add_batch(a_obs, c_obs, acts, rews, info["next_actor"], info["next_critic"], dones)
        a_obs, c_obs = na, nc

    for _ in range(5):
        stats = trainer.update(rb, batch_size=32)
        assert all(np.isfinite(v) for v in stats.values())
