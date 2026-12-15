"""Tests for 75+ channel telemetry, asymmetric obs contract, reward/anti-hacking, and vectorized env."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from apex_sim.env.racing_env import ApexRacingEnv, ApexVecRacingEnv
from apex_sim.env.rewards import RewardConfig, compute_step_rewards_np
from apex_sim.env.telemetry import ACTOR_OBS_DIM, ACTOR_STACKED_DIM, CRITIC_OBS_DIM

ROOT = Path(__file__).resolve().parents[1]


def test_telemetry_channel_count_and_asymmetric_split() -> None:
    env = ApexRacingEnv(track_id="track_01", car_class="gr4", assets_dir=ROOT / "assets")
    obs, info = env.reset()
    assert obs["actor"].shape == (ACTOR_STACKED_DIM,)
    assert obs["critic"].shape == (CRITIC_OBS_DIM,)
    assert ACTOR_OBS_DIM == 74
    assert CRITIC_OBS_DIM == 116

    # Check >= 75 flat telemetry channels
    tel = info["telemetry"]
    numeric_keys = [k for k, v in tel.items() if isinstance(v, (int, float))]
    assert len(numeric_keys) >= 75

    # Verify actor obs is strictly invariant to privileged fields (fz, alpha, kappa, tire_temp, car_descriptor)
    frame = info["frame"]
    a1 = frame.to_actor_obs().copy()
    c1 = frame.to_critic_obs().copy()

    frame.fz[:] = 9999.0
    frame.alpha[:] = 0.42
    frame.kappa[:] = -0.55
    frame.tire_temp[:] = 125.0
    frame.car_descriptor[:] = 0.99

    a2 = frame.to_actor_obs()
    c2 = frame.to_critic_obs()
    assert np.allclose(a1, a2, atol=1e-7), "Privileged fields leaked into actor_obs!"
    assert not np.allclose(c1, c2), "Critic obs must include privileged fields"


def test_trailbraking_anti_hacking_and_all_penalties() -> None:
    cfg = RewardConfig()
    fz_trail = np.array([4200.0, 4200.0, 2300.0, 2300.0])  # >50.5% front load
    kappa_clean = np.array([-0.06, -0.06, -0.02, -0.02])
    alpha_clean = np.array([0.08, 0.08, 0.06, 0.06])

    # 1. Straight-line braking -> 0.0 trailbraking reward
    _, c_str = compute_step_rewards_np(
        cfg, ds=0.5, dt_rl=0.02, speed_ms=35.0, heading_err=0.0, wheels_off=0, surface_worst=0,
        curr_curv=0.0, near_curv=0.0, steer_cmd=0.0, throttle=0.0, brake=0.45, prev_brake=0.60,
        fz=fz_trail, kappa=kappa_clean, alpha=alpha_clean, corner_cut=False, hit_wall=False,
        lap_completed=False, lap_valid=True, lap_time_s=10.0, par_time_s=90.0, step_count=100,
    )
    assert c_str["trailbraking"] == 0.0

    # 2. Locked-wheel braking -> 0.0 trailbraking reward
    _, c_lock = compute_step_rewards_np(
        cfg, ds=0.5, dt_rl=0.02, speed_ms=35.0, heading_err=0.0, wheels_off=0, surface_worst=0,
        curr_curv=0.015, near_curv=0.015, steer_cmd=0.35, throttle=0.0, brake=0.45, prev_brake=0.60,
        fz=fz_trail, kappa=np.array([-0.40, -0.40, -0.02, -0.02]), alpha=alpha_clean, corner_cut=False,
        hit_wall=False, lap_completed=False, lap_valid=True, lap_time_s=10.0, par_time_s=90.0, step_count=100,
    )
    assert c_lock["trailbraking"] == 0.0

    # 3. Genuine corner-entry trailbraking -> > 0.0
    _, c_good = compute_step_rewards_np(
        cfg, ds=0.6, dt_rl=0.02, speed_ms=32.0, heading_err=0.02, wheels_off=0, surface_worst=0,
        curr_curv=0.015, near_curv=0.015, steer_cmd=0.35, throttle=0.0, brake=0.35, prev_brake=0.55,
        fz=fz_trail, kappa=kappa_clean, alpha=alpha_clean, corner_cut=False, hit_wall=False,
        lap_completed=False, lap_valid=True, lap_time_s=10.0, par_time_s=90.0, step_count=100,
    )
    assert c_good["trailbraking"] > 0.0

    # 4. Penalties: off-track, slow pace, oversteer, understeer, corner cut
    _, c_pen = compute_step_rewards_np(
        cfg, ds=0.1, dt_rl=0.02, speed_ms=4.0, heading_err=0.0, wheels_off=4, surface_worst=3,
        curr_curv=0.0, near_curv=0.0, steer_cmd=0.5, throttle=0.0, brake=0.0, prev_brake=0.0,
        fz=fz_trail, kappa=kappa_clean, alpha=alpha_clean, corner_cut=True,
        hit_wall=False, lap_completed=False, lap_valid=False, lap_time_s=10.0, par_time_s=90.0, step_count=100,
    )
    assert c_pen["off_track"] < 0.0
    assert c_pen["slow_pace"] < 0.0
    assert c_pen["corner_cut"] < 0.0

    _, c_os = compute_step_rewards_np(
        cfg, ds=0.3, dt_rl=0.02, speed_ms=25.0, heading_err=0.0, wheels_off=0, surface_worst=0,
        curr_curv=0.01, near_curv=0.01, steer_cmd=0.4, throttle=1.0, brake=0.0, prev_brake=0.0,
        fz=fz_trail, kappa=kappa_clean, alpha=np.array([0.05, 0.05, 0.25, 0.25]), corner_cut=False,
        hit_wall=False, lap_completed=False, lap_valid=True, lap_time_s=10.0, par_time_s=90.0, step_count=100,
    )
    assert c_os["oversteer"] < 0.0

    _, c_us = compute_step_rewards_np(
        cfg, ds=0.3, dt_rl=0.02, speed_ms=25.0, heading_err=0.0, wheels_off=0, surface_worst=0,
        curr_curv=0.01, near_curv=0.01, steer_cmd=0.6, throttle=0.0, brake=0.0, prev_brake=0.0,
        fz=fz_trail, kappa=kappa_clean, alpha=np.array([0.28, 0.28, 0.05, 0.05]), corner_cut=False,
        hit_wall=False, lap_completed=False, lap_valid=True, lap_time_s=10.0, par_time_s=90.0, step_count=100,
    )
    assert c_us["understeer"] < 0.0


def test_vec_env_steps_heterogeneous_and_track10() -> None:
    vec = ApexVecRacingEnv(assets_dir=ROOT / "assets", num_envs=8, device="cpu", random_start=True)
    assignments = [("gr4", "track_01")] * 4 + [("gr3", "track_10")] * 2 + [("gr1", "track_08")] * 2
    vec.set_assignments(assignments)
    a_obs, c_obs = vec.reset_envs()
    assert a_obs.shape == (8, ACTOR_STACKED_DIM)
    assert c_obs.shape == (8, CRITIC_OBS_DIM)

    actions = torch.tensor([[0.0, 0.7, 0.0]] * 8, dtype=torch.float32)
    for _ in range(25):
        a_obs, c_obs, rew, dones, _ = vec.step(actions)
        assert torch.all(torch.isfinite(a_obs))
        assert torch.all(torch.isfinite(c_obs))
        assert torch.all(torch.isfinite(rew))
