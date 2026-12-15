"""75+ channel telemetry bus and strict Actor (transferable) vs. Critic (privileged) observation split."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from apex_sim.track.spline import LOOKAHEAD_DISTANCES_M

FRAME_STACK = 4

# Strictly transferable channels (no Fz, no true slip angles, no tire temps, no car_specs constants)
ACTOR_CHANNEL_NAMES: list[str] = [
    "vx_norm",
    "vy_norm",
    "vz_norm",
    "ax_g_norm",
    "ay_g_norm",
    "az_g_norm",
    "yaw_rate_norm",
    "pitch_rate_norm",
    "roll_rate_norm",
    "steer_cmd",
    "throttle",
    "brake",
    "rpm_norm",
    "gear_norm",
    "wheel_speed_fl_norm",
    "wheel_speed_fr_norm",
    "wheel_speed_rl_norm",
    "wheel_speed_rr_norm",
    "lat_offset_norm",
    "dist_left_norm",
    "dist_right_norm",
    "sin_heading_err",
    "cos_heading_err",
    *[f"lidar_{i}_norm" for i in range(11)],
    *[
        f"la_{int(d)}m_{feat}"
        for d in LOOKAHEAD_DISTANCES_M
        for feat in ("curvature", "grade", "banking", "width")
    ],
]
ACTOR_OBS_DIM = len(ACTOR_CHANNEL_NAMES)  # 74
ACTOR_STACKED_DIM = ACTOR_OBS_DIM * FRAME_STACK  # 296

PRIVILEGED_EXTRA_NAMES: list[str] = [
    "body_slip_beta",
    "pitch",
    "roll",
    "steer_vel_norm",
    "abs_active",
    "tc_active",
    *[
        f"wheel_{w}_{feat}"
        for w in ("fl", "fr", "rl", "rr")
        for feat in ("kappa", "alpha", "fz_norm", "util", "temp_norm", "surface_norm")
    ],
    "wheels_off_norm",
    "curr_curvature_norm",
    "curr_vert_curv_norm",
    "par_speed_ratio",
    *[f"car_desc_{i}" for i in range(8)],
]
CRITIC_OBS_DIM = ACTOR_OBS_DIM + len(PRIVILEGED_EXTRA_NAMES)  # 116


@dataclass
class TelemetryFrame:
    """Complete telemetry snapshot (80+ flat channels + arrays) for GUI and RL."""

    # Ego kinematics
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    vx: float
    vy: float
    vz: float
    speed_ms: float
    yaw_rate: float
    pitch_rate: float
    roll_rate: float
    ax_g: float
    ay_g: float
    az_g: float

    # Controls & powertrain
    steer_angle: float
    steer_cmd: float
    steer_vel: float
    throttle: float
    brake: float
    gear: int
    num_gears: int
    rpm: float
    max_rpm: float
    abs_active: bool
    tc_active: bool

    # 4-wheel arrays (FL, FR, RL, RR)
    wheel_omega: np.ndarray
    wheel_radius_m: float
    kappa: np.ndarray
    alpha: np.ndarray
    fz: np.ndarray
    fz_nominal_total: float
    util: np.ndarray
    tire_temp: np.ndarray
    surface: np.ndarray

    # Track-relative
    s: float
    lat_offset: float
    heading_err: float
    w_left: float
    w_right: float
    wheels_off: int
    curr_curvature: float
    curr_vert_curvature: float
    curr_grade: float
    curr_banking: float
    par_speed_ms: float

    # Sensors
    lidar: np.ndarray  # (11,)
    lookahead: np.ndarray  # (10, 4)

    # Privileged car descriptor (8,)
    car_descriptor: np.ndarray

    # Derived metadata
    wheel_spin_angle: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def to_actor_obs(self) -> np.ndarray:
        """Build 74-dim strictly transferable observation vector."""
        half_w = max(0.5 * (self.w_left + self.w_right), 1.0)
        dist_l = (self.w_left - self.lat_offset) / 15.0
        dist_r = (self.w_right + self.lat_offset) / 15.0
        w_spd = (self.wheel_omega * self.wheel_radius_m) / 100.0
        la_scaled = np.column_stack(
            [
                np.clip(self.lookahead[:, 0] * 50.0, -2.0, 2.0),
                np.clip(self.lookahead[:, 1] / 0.4, -1.5, 1.5),
                np.clip(self.lookahead[:, 2] / 0.35, -1.5, 1.5),
                np.clip(self.lookahead[:, 3] / 20.0, 0.0, 2.0),
            ]
        ).reshape(-1)

        base = np.array(
            [
                self.vx / 100.0,
                self.vy / 30.0,
                self.vz / 15.0,
                self.ax_g / 5.0,
                self.ay_g / 5.0,
                self.az_g / 5.0,
                self.yaw_rate / 3.0,
                self.pitch_rate / 2.0,
                self.roll_rate / 2.0,
                self.steer_cmd,
                self.throttle,
                self.brake,
                self.rpm / max(self.max_rpm, 1.0),
                self.gear / max(float(self.num_gears), 1.0),
                w_spd[0],
                w_spd[1],
                w_spd[2],
                w_spd[3],
                np.clip(self.lat_offset / half_w, -3.0, 3.0),
                np.clip(dist_l, -2.0, 2.0),
                np.clip(dist_r, -2.0, 2.0),
                math.sin(self.heading_err),
                math.cos(self.heading_err),
            ],
            dtype=np.float32,
        )
        lidar_norm = np.clip(self.lidar / 120.0, 0.0, 1.0).astype(np.float32)
        return np.concatenate([base, lidar_norm, la_scaled.astype(np.float32)])

    def to_critic_obs(self) -> np.ndarray:
        """Build 116-dim full privileged observation vector for Critic."""
        actor_part = self.to_actor_obs()
        beta = math.atan2(self.vy, max(abs(self.vx), 1.0))
        wheel_priv = []
        fz_ref = max(self.fz_nominal_total * 0.25, 100.0)
        for i in range(4):
            wheel_priv.extend(
                [
                    float(np.clip(self.kappa[i], -1.5, 1.5)),
                    float(np.clip(self.alpha[i], -1.0, 1.0)),
                    float(np.clip(self.fz[i] / fz_ref, 0.0, 4.0)),
                    float(np.clip(self.util[i], 0.0, 1.5)),
                    float((self.tire_temp[i] - 85.0) / 50.0),
                    float(self.surface[i]) / 4.0,
                ]
            )
        extra = np.array(
            [
                beta,
                self.pitch,
                self.roll,
                self.steer_vel / 5.0,
                1.0 if self.abs_active else 0.0,
                1.0 if self.tc_active else 0.0,
                *wheel_priv,
                self.wheels_off / 4.0,
                float(np.clip(self.curr_curvature * 50.0, -2.0, 2.0)),
                float(np.clip(self.curr_vert_curvature * 50.0, -2.0, 2.0)),
                float(np.clip(self.speed_ms / max(self.par_speed_ms, 5.0), 0.0, 2.0)),
            ],
            dtype=np.float32,
        )
        return np.concatenate([actor_part, extra, self.car_descriptor.astype(np.float32)])

    def to_dict(self) -> dict[str, Any]:
        """Export 80+ flat channels + structured arrays for GUI telemetry streaming."""
        beta_deg = math.degrees(math.atan2(self.vy, max(abs(self.vx), 1.0)))
        d: dict[str, Any] = {
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "yaw": float(self.yaw),
            "pitch": float(self.pitch),
            "roll": float(self.roll),
            "vx": float(self.vx),
            "vy": float(self.vy),
            "vz": float(self.vz),
            "speed_ms": float(self.speed_ms),
            "speed_kmh": float(self.speed_ms * 3.6),
            "body_slip_deg": float(beta_deg),
            "ax_g": float(self.ax_g),
            "ay_g": float(self.ay_g),
            "az_g": float(self.az_g),
            "yaw_rate": float(self.yaw_rate),
            "pitch_rate": float(self.pitch_rate),
            "roll_rate": float(self.roll_rate),
            "steer_angle": float(self.steer_angle),
            "steer_cmd": float(self.steer_cmd),
            "steer_vel": float(self.steer_vel),
            "throttle": float(self.throttle),
            "brake": float(self.brake),
            "gear": int(self.gear),
            "rpm": float(self.rpm),
            "rpm_norm": float(self.rpm / max(self.max_rpm, 1.0)),
            "abs_active": int(self.abs_active),
            "tc_active": int(self.tc_active),
            "s": float(self.s),
            "lat_offset": float(self.lat_offset),
            "heading_err": float(self.heading_err),
            "dist_left": float(self.w_left - self.lat_offset),
            "dist_right": float(self.w_right + self.lat_offset),
            "wheels_off": int(self.wheels_off),
            "curr_curvature": float(self.curr_curvature),
            "curr_grade": float(self.curr_grade),
            "curr_banking": float(self.curr_banking),
            "la_curv_near": float(self.lookahead[1, 0]),
            "la_curv_mid": float(self.lookahead[5, 0]),
            "la_curv_far": float(self.lookahead[9, 0]),
            "la_grade_near": float(self.lookahead[1, 1]),
        }
        for idx, name in enumerate(("fl", "fr", "rl", "rr")):
            d[f"{name}_omega"] = float(self.wheel_omega[idx])
            d[f"{name}_kappa"] = float(self.kappa[idx])
            d[f"{name}_alpha_deg"] = float(math.degrees(self.alpha[idx]))
            d[f"{name}_fz_n"] = float(self.fz[idx])
            d[f"{name}_util"] = float(self.util[idx])
            d[f"{name}_temp_c"] = float(self.tire_temp[idx])
            d[f"{name}_surface"] = int(self.surface[idx])
        for i in range(11):
            d[f"lidar_{i}"] = float(self.lidar[i])
        return d


class FrameStacker:
    """Maintains a 4-frame history stack of transferable actor observations."""

    def __init__(self, obs_dim: int = ACTOR_OBS_DIM, stack_size: int = FRAME_STACK) -> None:
        self.obs_dim = obs_dim
        self.stack_size = stack_size
        self.buf = np.zeros((stack_size, obs_dim), dtype=np.float32)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        self.buf[:] = obs[None, :]
        return self.buf.reshape(-1).copy()

    def push(self, obs: np.ndarray) -> np.ndarray:
        self.buf[:-1] = self.buf[1:]
        self.buf[-1] = obs
        return self.buf.reshape(-1).copy()


def build_batch_obs_torch(
    veh: Any,
    proj: dict[str, torch.Tensor],
    lidar: torch.Tensor,
    lookahead: torch.Tensor,
    steer_cmd: torch.Tensor,
    wheels_off: torch.Tensor,
    par_speed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build batched (actor_obs [B, 74], critic_obs [B, 116]) tensors on GPU/CPU."""
    half_w = torch.clamp(0.5 * (proj["w_left"] + proj["w_right"]), min=1.0)
    dist_l = torch.clamp((proj["w_left"] - proj["lat_offset"]) / 15.0, -2.0, 2.0)
    dist_r = torch.clamp((proj["w_right"] + proj["lat_offset"]) / 15.0, -2.0, 2.0)
    w_spd = (veh.wheel_omega * veh.wheel_radius) / 100.0

    la_scaled = torch.stack(
        [
            torch.clamp(lookahead[..., 0] * 50.0, -2.0, 2.0),
            torch.clamp(lookahead[..., 1] / 0.4, -1.5, 1.5),
            torch.clamp(lookahead[..., 2] / 0.35, -1.5, 1.5),
            torch.clamp(lookahead[..., 3] / 20.0, 0.0, 2.0),
        ],
        dim=-1,
    ).reshape(veh.batch_size, -1)

    actor_base = torch.stack(
        [
            veh.vx / 100.0,
            veh.vy / 30.0,
            veh.vz / 15.0,
            (veh.ax_filt / 9.81) / 5.0,
            (veh.ay_filt / 9.81) / 5.0,
            veh.az_g / 5.0,
            veh.yaw_rate / 3.0,
            veh.pitch_rate / 2.0,
            veh.roll_rate / 2.0,
            steer_cmd,
            veh.throttle,
            veh.brake,
            veh.rpm / torch.clamp(veh.max_rpm.squeeze(-1), min=1.0),
            veh.gear.float() / torch.clamp(veh.num_gears.float(), min=1.0),
            w_spd[:, 0],
            w_spd[:, 1],
            w_spd[:, 2],
            w_spd[:, 3],
            torch.clamp(proj["lat_offset"] / half_w, -3.0, 3.0),
            dist_l,
            dist_r,
            torch.sin(proj["heading_err"]),
            torch.cos(proj["heading_err"]),
        ],
        dim=-1,
    )
    lidar_norm = torch.clamp(lidar / 120.0, 0.0, 1.0)
    actor_obs = torch.cat([actor_base, lidar_norm, la_scaled], dim=-1)

    # Privileged critic features
    beta = torch.atan2(veh.vy, torch.clamp(torch.abs(veh.vx), min=1.0))
    fz_ref = torch.clamp(veh.fz0, min=100.0)
    wheel_priv = torch.stack(
        [
            torch.clamp(veh.last_kappa, -1.5, 1.5),
            torch.clamp(veh.last_alpha, -1.0, 1.0),
            torch.clamp(veh.last_fz / fz_ref, 0.0, 4.0),
            torch.clamp(veh.last_util, 0.0, 1.5),
            (veh.tire_temp - 85.0) / 50.0,
            veh.last_surface.float() / 4.0,
        ],
        dim=-1,
    ).reshape(veh.batch_size, -1)  # (B, 24)

    zeros = torch.zeros_like(beta)
    extra = torch.stack(
        [
            beta,
            veh.pitch,
            veh.roll,
            veh.steer_vel / 5.0,
            zeros,
            zeros,
        ],
        dim=-1,
    )
    tail = torch.stack(
        [
            wheels_off.float() / 4.0,
            torch.clamp(proj["curvature"] * 50.0, -2.0, 2.0),
            torch.clamp(proj["vert_curvature"] * 50.0, -2.0, 2.0),
            torch.clamp(torch.hypot(veh.vx, veh.vy) / torch.clamp(par_speed, min=5.0), 0.0, 2.0),
        ],
        dim=-1,
    )
    critic_obs = torch.cat([actor_obs, extra, wheel_priv, tail, veh.descriptor_t], dim=-1)
    return actor_obs, critic_obs
