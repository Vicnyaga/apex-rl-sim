"""Decomposed competitive racing reward & penalty engine (NumPy & PyTorch).

Rewards:
- progress (faster forward progress & lap time bonus)
- on_track (staying within FIA track limits)
- trailbraking (corner-entry progressive brake release + turn-in + front load transfer)

Penalties:
- off_track (3-4 wheels outside white line / grass / gravel / wall)
- slow_pace (below curvature-aware speed floor or coasting on straight)
- oversteer (excess rear slip angle beyond front slip)
- understeer (excess front slip angle saturation during steering)
- corner_cut (cutting inside apex / skipping checkpoint gate)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class RewardConfig:
    w_progress: float = 1.25
    w_speed_bonus: float = 0.25
    w_lap_bonus: float = 60.0
    w_on_track: float = 0.08
    w_trailbraking: float = 0.45
    w_off_track: float = 0.65
    w_wall_crash: float = 18.0
    w_slow_pace: float = 0.30
    w_oversteer: float = 0.40
    w_understeer: float = 0.35
    w_corner_cut: float = 12.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_step_rewards_np(
    cfg: RewardConfig,
    ds: float,
    dt_rl: float,
    speed_ms: float,
    heading_err: float,
    wheels_off: int,
    surface_worst: int,
    curr_curv: float,
    near_curv: float,
    steer_cmd: float,
    throttle: float,
    brake: float,
    prev_brake: float,
    fz: np.ndarray,
    kappa: np.ndarray,
    alpha: np.ndarray,
    corner_cut: bool,
    hit_wall: bool,
    lap_completed: bool,
    lap_valid: bool,
    lap_time_s: float,
    par_time_s: float,
    step_count: int,
) -> tuple[float, dict[str, float]]:
    """Compute scalar reward and decomposed component dictionary for 1 step."""
    # 1. Progress & shorter lap time
    v_along = max(0.0, speed_ms * np.cos(heading_err))
    r_prog = cfg.w_progress * (ds / max(dt_rl * 50.0, 0.1)) + cfg.w_speed_bonus * (v_along / 100.0)
    if lap_completed and lap_valid and lap_time_s > 1.0:
        r_prog += cfg.w_lap_bonus * min(2.0, par_time_s / lap_time_s)

    # 2. Staying on track
    r_track = cfg.w_on_track if (wheels_off <= 2 and ds > 0.05) else 0.0

    # 3. Trailbraking (strictly gated against farming)
    active_curv = curr_curv if abs(curr_curv) > 0.004 else near_curv
    in_corner_entry = (abs(curr_curv) > 0.005) or (abs(near_curv) > 0.006)
    turn_sign = 1.0 if active_curv >= 0.0 else -1.0
    steering_in = (steer_cmd * turn_sign) > 0.06
    modulating_brake = (0.05 < brake < 0.85) and ((brake - prev_brake) <= 0.02)
    fz_total = max(float(np.sum(fz)), 1.0)
    front_load_frac = float(fz[0] + fz[1]) / fz_total
    front_loaded = front_load_frac > 0.505
    no_lockup = float(min(kappa[0], kappa[1])) > -0.15

    front_alpha = 0.5 * (abs(float(alpha[0])) + abs(float(alpha[1])))
    rear_alpha = 0.5 * (abs(float(alpha[2])) + abs(float(alpha[3])))
    os_excess = max(0.0, rear_alpha - front_alpha - 0.055)
    us_excess = max(0.0, front_alpha - rear_alpha - 0.065)

    r_trail = 0.0
    if in_corner_entry and steering_in and modulating_brake and front_loaded and no_lockup and os_excess < 0.04 and ds > 0.1 and speed_ms > 8.0:
        # Peak reward around brake 0.20..0.55 while turning cleanly into apex
        mod_score = 1.0 - abs(brake - 0.35) / 0.50
        r_trail = cfg.w_trailbraking * max(0.1, mod_score) * min(1.0, abs(steer_cmd) * 2.5)

    # 4. Off-track penalty
    p_off = 0.0
    if wheels_off >= 3:
        surf_mult = 1.0 if surface_worst <= 1 else (1.5 if surface_worst == 2 else 2.2)
        p_off = -cfg.w_off_track * (wheels_off - 2) * 0.5 * surf_mult
    if hit_wall:
        p_off -= cfg.w_wall_crash

    # 5. Going slower penalty (after 1.5 s launch grace = 75 RL steps)
    p_slow = 0.0
    if step_count > 75:
        curv_mag = max(abs(curr_curv), abs(near_curv))
        min_floor = max(8.0, 22.0 - 400.0 * curv_mag)
        if speed_ms < min_floor:
            p_slow -= cfg.w_slow_pace * ((min_floor - speed_ms) / min_floor)
        # Straight coasting penalty
        if curv_mag < 0.0025 and throttle < 0.25 and brake < 0.05 and speed_ms > 10.0:
            p_slow -= cfg.w_slow_pace * 0.5

    # 6. Oversteer penalty
    p_os = -cfg.w_oversteer * min(2.0, os_excess * 12.0) if (speed_ms > 5.0 and os_excess > 0.0) else 0.0

    # 7. Understeer penalty
    p_us = (
        -cfg.w_understeer * min(2.0, us_excess * 12.0)
        if (speed_ms > 8.0 and abs(steer_cmd) > 0.20 and us_excess > 0.0)
        else 0.0
    )

    # 8. Corner-cutting penalty
    p_cut = -cfg.w_corner_cut if corner_cut else 0.0

    comps = {
        "progress": float(r_prog),
        "on_track": float(r_track),
        "trailbraking": float(r_trail),
        "off_track": float(p_off),
        "slow_pace": float(p_slow),
        "oversteer": float(p_os),
        "understeer": float(p_us),
        "corner_cut": float(p_cut),
    }
    total = float(sum(comps.values()))
    return total, comps


@torch.no_grad()
def compute_step_rewards_torch(
    cfg: RewardConfig,
    ds: torch.Tensor,
    dt_rl: float,
    speed_ms: torch.Tensor,
    heading_err: torch.Tensor,
    wheels_off: torch.Tensor,
    surface_worst: torch.Tensor,
    curr_curv: torch.Tensor,
    near_curv: torch.Tensor,
    steer_cmd: torch.Tensor,
    throttle: torch.Tensor,
    brake: torch.Tensor,
    prev_brake: torch.Tensor,
    fz: torch.Tensor,
    kappa: torch.Tensor,
    alpha: torch.Tensor,
    corner_cut: torch.Tensor,
    hit_wall: torch.Tensor,
    lap_completed: torch.Tensor,
    lap_valid: torch.Tensor,
    lap_time_s: torch.Tensor,
    par_time_s: torch.Tensor,
    step_count: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Vectorized PyTorch reward engine matching compute_step_rewards_np."""
    v_along = torch.clamp(speed_ms * torch.cos(heading_err), min=0.0)
    r_prog = cfg.w_progress * (ds / max(dt_rl * 50.0, 0.1)) + cfg.w_speed_bonus * (v_along / 100.0)
    lap_win = lap_completed & lap_valid & (lap_time_s > 1.0)
    r_prog = r_prog + torch.where(
        lap_win,
        cfg.w_lap_bonus * torch.clamp(par_time_s / torch.clamp(lap_time_s, min=1.0), max=2.0),
        torch.zeros_like(r_prog),
    )

    r_track = torch.where((wheels_off <= 2) & (ds > 0.05), torch.full_like(r_prog, cfg.w_on_track), torch.zeros_like(r_prog))

    active_curv = torch.where(torch.abs(curr_curv) > 0.004, curr_curv, near_curv)
    in_corner_entry = (torch.abs(curr_curv) > 0.005) | (torch.abs(near_curv) > 0.006)
    turn_sign = torch.where(active_curv >= 0.0, torch.ones_like(active_curv), -torch.ones_like(active_curv))
    steering_in = (steer_cmd * turn_sign) > 0.06
    modulating_brake = (brake > 0.05) & (brake < 0.85) & ((brake - prev_brake) <= 0.02)

    fz_total = torch.clamp(torch.sum(fz, dim=-1), min=1.0)
    front_loaded = ((fz[:, 0] + fz[:, 1]) / fz_total) > 0.505
    no_lockup = torch.minimum(kappa[:, 0], kappa[:, 1]) > -0.15

    front_alpha = 0.5 * (torch.abs(alpha[:, 0]) + torch.abs(alpha[:, 1]))
    rear_alpha = 0.5 * (torch.abs(alpha[:, 2]) + torch.abs(alpha[:, 3]))
    os_excess = torch.clamp(rear_alpha - front_alpha - 0.055, min=0.0)
    us_excess = torch.clamp(front_alpha - rear_alpha - 0.065, min=0.0)

    tb_gate = in_corner_entry & steering_in & modulating_brake & front_loaded & no_lockup & (os_excess < 0.04) & (ds > 0.1) & (speed_ms > 8.0)
    mod_score = torch.clamp(1.0 - torch.abs(brake - 0.35) / 0.50, min=0.1)
    r_trail = torch.where(
        tb_gate,
        cfg.w_trailbraking * mod_score * torch.clamp(torch.abs(steer_cmd) * 2.5, max=1.0),
        torch.zeros_like(r_prog),
    )

    surf_mult = torch.where(
        surface_worst <= 1,
        torch.ones_like(r_prog),
        torch.where(surface_worst == 2, torch.full_like(r_prog, 1.5), torch.full_like(r_prog, 2.2)),
    )
    p_off = torch.where(
        wheels_off >= 3,
        -cfg.w_off_track * (wheels_off.float() - 2.0) * 0.5 * surf_mult,
        torch.zeros_like(r_prog),
    )
    p_off = p_off - torch.where(hit_wall, torch.full_like(r_prog, cfg.w_wall_crash), torch.zeros_like(r_prog))

    curv_mag = torch.maximum(torch.abs(curr_curv), torch.abs(near_curv))
    min_floor = torch.clamp(22.0 - 400.0 * curv_mag, min=8.0)
    after_grace = step_count > 75
    p_slow = torch.where(
        after_grace & (speed_ms < min_floor),
        -cfg.w_slow_pace * ((min_floor - speed_ms) / min_floor),
        torch.zeros_like(r_prog),
    )
    coasting = after_grace & (curv_mag < 0.0025) & (throttle < 0.25) & (brake < 0.05) & (speed_ms > 10.0)
    p_slow = p_slow - torch.where(coasting, torch.full_like(r_prog, cfg.w_slow_pace * 0.5), torch.zeros_like(r_prog))

    p_os = torch.where(
        (speed_ms > 5.0) & (os_excess > 0.0),
        -cfg.w_oversteer * torch.clamp(os_excess * 12.0, max=2.0),
        torch.zeros_like(r_prog),
    )
    p_us = torch.where(
        (speed_ms > 8.0) & (torch.abs(steer_cmd) > 0.20) & (us_excess > 0.0),
        -cfg.w_understeer * torch.clamp(us_excess * 12.0, max=2.0),
        torch.zeros_like(r_prog),
    )
    p_cut = torch.where(corner_cut, torch.full_like(r_prog, -cfg.w_corner_cut), torch.zeros_like(r_prog))

    total = r_prog + r_track + r_trail + p_off + p_slow + p_os + p_us + p_cut
    comps = {
        "progress": r_prog,
        "on_track": r_track,
        "trailbraking": r_trail,
        "off_track": p_off,
        "slow_pace": p_slow,
        "oversteer": p_os,
        "understeer": p_us,
        "corner_cut": p_cut,
    }
    return total, comps
