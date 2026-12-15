"""GPU-batched 200 Hz 4-wheel Pacejka vehicle dynamics engine (PyTorch)."""

from __future__ import annotations

import math

import numpy as np
import torch

from apex_sim.physics.car_specs import CarSpec
from apex_sim.physics.pacejka import (
    SURFACE_DRAG_MAP,
    SURFACE_GRIP_MAP,
    V_EPS_SLIP,
    combined_slip_forces_torch,
)

GRAVITY = 9.81
AIR_DENSITY = 1.225
OPTIMAL_TIRE_TEMP_C = 85.0


class VehicleBatchTorch:
    """Vectorized 200 Hz Pacejka physics for `batch_size` parallel heterogeneous cars."""

    def __init__(
        self,
        car_specs: list[CarSpec],
        device: str | torch.device = "cpu",
        dt: float = 0.005,
    ) -> None:
        self.batch_size = len(car_specs)
        self.device = torch.device(device)
        self.dt = float(dt)
        self.specs = list(car_specs)

        bsz = self.batch_size
        dev = self.device

        # Base per-env parameters (B, 1) so heterogeneous classes train simultaneously
        def _t(vals: list[float]) -> torch.Tensor:
            return torch.tensor(vals, dtype=torch.float32, device=dev).unsqueeze(-1)

        self.base_mass = _t([s.mass_kg for s in car_specs])
        self.base_power_kw = _t([s.peak_power_kw for s in car_specs])
        self.base_max_torque = _t([s.max_torque_nm for s in car_specs])
        self.max_rpm = _t([s.max_rpm for s in car_specs])
        self.shift_rpm = _t([s.shift_rpm for s in car_specs])
        self.idle_rpm = _t([s.idle_rpm for s in car_specs])
        self.front_drive_split = _t([s.front_drive_split for s in car_specs])
        self.num_gears = torch.tensor([s.num_gears for s in car_specs], dtype=torch.long, device=dev)
        self.final_drive = _t([s.final_drive for s in car_specs])

        # Pad gear ratios to 7 gears
        gr_mat = torch.ones((bsz, 7), dtype=torch.float32, device=dev)
        for i, s in enumerate(car_specs):
            for g_i, ratio in enumerate(s.gear_ratios):
                gr_mat[i, g_i] = ratio
            if len(s.gear_ratios) < 7:
                gr_mat[i, len(s.gear_ratios) :] = s.gear_ratios[-1]
        self.gear_ratios = gr_mat

        self.wheelbase = _t([s.wheelbase_m for s in car_specs])
        self.front_track = _t([s.front_track_m for s in car_specs])
        self.rear_track = _t([s.rear_track_m for s in car_specs])
        self.wheel_radius = _t([s.wheel_radius_m for s in car_specs])
        self.wheel_inertia = _t([s.wheel_inertia_kgm2 for s in car_specs])
        self.cg_height = _t([s.cg_height_m for s in car_specs])
        self.front_weight_frac = _t([s.front_weight_frac for s in car_specs])
        self.roll_stiffness_front = _t([s.roll_stiffness_front for s in car_specs])

        self.base_mu0 = _t([s.tire_mu0 for s in car_specs])
        self.pacejka_b = _t([s.pacejka_b for s in car_specs])
        self.pacejka_c = _t([s.pacejka_c for s in car_specs])
        self.pacejka_e = _t([s.pacejka_e for s in car_specs])
        self.load_sens = _t([s.load_sensitivity for s in car_specs])
        self.base_cl_a = _t([s.aero_cl_a for s in car_specs])
        self.aero_cd_a = _t([s.aero_cd_a for s in car_specs])
        self.base_aero_front = _t([s.aero_front_frac for s in car_specs])
        self.max_brake_torque = _t([s.max_brake_torque_nm for s in car_specs])
        self.base_brake_bias = _t([s.brake_bias_front for s in car_specs])
        self.max_steer = _t([s.max_steer_rad for s in car_specs])
        self.steer_rate = _t([s.steer_rate_rad_s for s in car_specs])

        # Active randomized parameters
        self.mu0 = self.base_mu0.clone()
        self.cl_a = self.base_cl_a.clone()
        self.aero_front_frac = self.base_aero_front.clone()
        self.brake_bias_front = self.base_brake_bias.clone()

        # Wheel offsets (B, 4)
        half_wb = 0.5 * self.wheelbase
        self.wheel_x = torch.cat([half_wb, half_wb, -half_wb, -half_wb], dim=1)
        self.wheel_y = torch.cat(
            [0.5 * self.front_track, -0.5 * self.front_track, 0.5 * self.rear_track, -0.5 * self.rear_track],
            dim=1,
        )
        self.iz = self.base_mass * (0.28 * self.wheelbase ** 2 + 0.25 * self.rear_track ** 2)
        self.fz0 = self.base_mass * GRAVITY * 0.25

        self.surf_grip_lut = torch.tensor(SURFACE_GRIP_MAP, dtype=torch.float32, device=dev)
        self.surf_drag_lut = torch.tensor(SURFACE_DRAG_MAP, dtype=torch.float32, device=dev)

        # Descriptor matrix (B, 8)
        desc = np.asarray([s.descriptor_vector() for s in car_specs], dtype=np.float32)
        self.descriptor_t = torch.from_numpy(desc).to(dev)

        # Dynamic state tensors
        self.x = torch.zeros(bsz, device=dev)
        self.y = torch.zeros(bsz, device=dev)
        self.z = torch.zeros(bsz, device=dev)
        self.yaw = torch.zeros(bsz, device=dev)
        self.vx = torch.zeros(bsz, device=dev)
        self.vy = torch.zeros(bsz, device=dev)
        self.vz = torch.zeros(bsz, device=dev)
        self.yaw_rate = torch.zeros(bsz, device=dev)
        self.pitch = torch.zeros(bsz, device=dev)
        self.roll = torch.zeros(bsz, device=dev)
        self.pitch_rate = torch.zeros(bsz, device=dev)
        self.roll_rate = torch.zeros(bsz, device=dev)

        self.steer_angle = torch.zeros(bsz, device=dev)
        self.steer_vel = torch.zeros(bsz, device=dev)
        self.throttle = torch.zeros(bsz, device=dev)
        self.brake = torch.zeros(bsz, device=dev)
        self.gear = torch.ones(bsz, dtype=torch.long, device=dev)
        self.rpm = self.idle_rpm.squeeze(-1).clone()

        self.wheel_omega = torch.zeros((bsz, 4), device=dev)
        self.tire_temp = torch.full((bsz, 4), 65.0, device=dev)
        self.ax_filt = torch.zeros(bsz, device=dev)
        self.ay_filt = torch.zeros(bsz, device=dev)
        self.az_g = torch.ones(bsz, device=dev)

        self.last_fz = self.fz0.repeat(1, 4)
        self.last_kappa = torch.zeros((bsz, 4), device=dev)
        self.last_alpha = torch.zeros((bsz, 4), device=dev)
        self.last_util = torch.zeros((bsz, 4), device=dev)
        self.last_surface = torch.zeros((bsz, 4), dtype=torch.long, device=dev)

    def update_stage_specs(self, env_ids: torch.Tensor, new_specs: list[CarSpec]) -> None:
        """Reassign car specs on specific env indices (e.g. heterogeneous curriculum rehearsal)."""
        for idx_pos, spec in zip(env_ids.tolist(), new_specs):
            self.specs[idx_pos] = spec
            self.base_mass[idx_pos, 0] = spec.mass_kg
            self.base_power_kw[idx_pos, 0] = spec.peak_power_kw
            self.base_max_torque[idx_pos, 0] = spec.max_torque_nm
            self.max_rpm[idx_pos, 0] = spec.max_rpm
            self.shift_rpm[idx_pos, 0] = spec.shift_rpm
            self.idle_rpm[idx_pos, 0] = spec.idle_rpm
            self.front_drive_split[idx_pos, 0] = spec.front_drive_split
            self.num_gears[idx_pos] = spec.num_gears
            self.final_drive[idx_pos, 0] = spec.final_drive
            for g_i, ratio in enumerate(spec.gear_ratios):
                self.gear_ratios[idx_pos, g_i] = ratio
            if len(spec.gear_ratios) < 7:
                self.gear_ratios[idx_pos, len(spec.gear_ratios) :] = spec.gear_ratios[-1]
            self.wheelbase[idx_pos, 0] = spec.wheelbase_m
            self.front_track[idx_pos, 0] = spec.front_track_m
            self.rear_track[idx_pos, 0] = spec.rear_track_m
            self.wheel_radius[idx_pos, 0] = spec.wheel_radius_m
            self.wheel_inertia[idx_pos, 0] = spec.wheel_inertia_kgm2
            self.cg_height[idx_pos, 0] = spec.cg_height_m
            self.front_weight_frac[idx_pos, 0] = spec.front_weight_frac
            self.roll_stiffness_front[idx_pos, 0] = spec.roll_stiffness_front
            self.base_mu0[idx_pos, 0] = spec.tire_mu0
            self.pacejka_b[idx_pos, 0] = spec.pacejka_b
            self.pacejka_c[idx_pos, 0] = spec.pacejka_c
            self.pacejka_e[idx_pos, 0] = spec.pacejka_e
            self.load_sens[idx_pos, 0] = spec.load_sensitivity
            self.base_cl_a[idx_pos, 0] = spec.aero_cl_a
            self.aero_cd_a[idx_pos, 0] = spec.aero_cd_a
            self.base_aero_front[idx_pos, 0] = spec.aero_front_frac
            self.max_brake_torque[idx_pos, 0] = spec.max_brake_torque_nm
            self.base_brake_bias[idx_pos, 0] = spec.brake_bias_front
            self.max_steer[idx_pos, 0] = spec.max_steer_rad
            self.steer_rate[idx_pos, 0] = spec.steer_rate_rad_s
            self.descriptor_t[idx_pos] = torch.tensor(spec.descriptor_vector(), dtype=torch.float32, device=self.device)

        half_wb = 0.5 * self.wheelbase[env_ids]
        self.wheel_x[env_ids] = torch.cat([half_wb, half_wb, -half_wb, -half_wb], dim=1)
        self.wheel_y[env_ids] = torch.cat(
            [
                0.5 * self.front_track[env_ids],
                -0.5 * self.front_track[env_ids],
                0.5 * self.rear_track[env_ids],
                -0.5 * self.rear_track[env_ids],
            ],
            dim=1,
        )
        self.iz[env_ids] = self.base_mass[env_ids] * (
            0.28 * self.wheelbase[env_ids] ** 2 + 0.25 * self.rear_track[env_ids] ** 2
        )
        self.fz0[env_ids] = self.base_mass[env_ids] * GRAVITY * 0.25
        self.mu0[env_ids] = self.base_mu0[env_ids]
        self.cl_a[env_ids] = self.base_cl_a[env_ids]
        self.aero_front_frac[env_ids] = self.base_aero_front[env_ids]
        self.brake_bias_front[env_ids] = self.base_brake_bias[env_ids]

    def randomize_dynamics(self, env_ids: torch.Tensor, dr_scale: float = 0.0) -> None:
        """Apply episode-level domain randomization (+/- dr_scale) for sim-to-real robustness."""
        n = len(env_ids)
        if dr_scale <= 0.0:
            self.mu0[env_ids] = self.base_mu0[env_ids]
            self.cl_a[env_ids] = self.base_cl_a[env_ids]
            self.aero_front_frac[env_ids] = self.base_aero_front[env_ids]
            self.brake_bias_front[env_ids] = self.base_brake_bias[env_ids]
            return
        rnd = (torch.rand((n, 4), device=self.device) * 2.0 - 1.0) * dr_scale
        self.mu0[env_ids] = self.base_mu0[env_ids] * (1.0 + rnd[:, 0:1])
        self.cl_a[env_ids] = self.base_cl_a[env_ids] * (1.0 + rnd[:, 1:2])
        self.aero_front_frac[env_ids] = torch.clamp(self.base_aero_front[env_ids] + 0.03 * rnd[:, 2:3] / max(dr_scale, 1e-4), 0.32, 0.55)
        self.brake_bias_front[env_ids] = torch.clamp(self.base_brake_bias[env_ids] + 0.02 * rnd[:, 3:4] / max(dr_scale, 1e-4), 0.48, 0.65)

    def reset_envs(
        self,
        env_ids: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        yaw: torch.Tensor,
        speed: torch.Tensor | float = 0.0,
    ) -> None:
        spd = torch.as_tensor(speed, dtype=torch.float32, device=self.device)
        if spd.ndim == 0:
            spd = spd.expand(len(env_ids))
        self.x[env_ids] = x
        self.y[env_ids] = y
        self.z[env_ids] = z
        self.yaw[env_ids] = yaw
        self.vx[env_ids] = spd
        self.vy[env_ids] = 0.0
        self.vz[env_ids] = 0.0
        self.yaw_rate[env_ids] = 0.0
        self.pitch[env_ids] = 0.0
        self.roll[env_ids] = 0.0
        self.pitch_rate[env_ids] = 0.0
        self.roll_rate[env_ids] = 0.0
        self.steer_angle[env_ids] = 0.0
        self.steer_vel[env_ids] = 0.0
        self.throttle[env_ids] = 0.0
        self.brake[env_ids] = 0.0
        self.gear[env_ids] = 1
        self.rpm[env_ids] = self.idle_rpm[env_ids, 0]
        w0 = spd.unsqueeze(-1) / self.wheel_radius[env_ids]
        self.wheel_omega[env_ids] = w0.repeat(1, 4)
        self.tire_temp[env_ids] = 65.0
        self.ax_filt[env_ids] = 0.0
        self.ay_filt[env_ids] = 0.0
        self.az_g[env_ids] = 1.0
        self.last_fz[env_ids] = self.fz0[env_ids].repeat(1, 4)
        self.last_kappa[env_ids] = 0.0
        self.last_alpha[env_ids] = 0.0
        self.last_util[env_ids] = 0.0
        self.last_surface[env_ids] = 0

    def get_wheel_world_xy(self) -> torch.Tensor:
        """Return (B, 4, 2) world XY positions for FL, FR, RL, RR."""
        cy = torch.cos(self.yaw).unsqueeze(-1)
        sy = torch.sin(self.yaw).unsqueeze(-1)
        wx = self.x.unsqueeze(-1) + self.wheel_x * cy - self.wheel_y * sy
        wy = self.y.unsqueeze(-1) + self.wheel_x * sy + self.wheel_y * cy
        return torch.stack([wx, wy], dim=-1)

    @torch.no_grad()
    def step(
        self,
        steer_cmd: torch.Tensor,
        throttle_cmd: torch.Tensor,
        brake_cmd: torch.Tensor,
        grade: torch.Tensor,
        banking: torch.Tensor,
        vert_curv: torch.Tensor,
        heading_err: torch.Tensor,
        z_surface: torch.Tensor,
        wheel_surfaces: torch.Tensor,
    ) -> None:
        """Advance all parallel vehicles by dt (default 0.005 s = 200 Hz)."""
        dt = self.dt
        steer_cmd = torch.clamp(steer_cmd, -1.0, 1.0)
        throttle_cmd = torch.clamp(throttle_cmd, 0.0, 1.0)
        brake_cmd = torch.clamp(brake_cmd, 0.0, 1.0)

        target_steer = steer_cmd * self.max_steer.squeeze(-1)
        max_d = self.steer_rate.squeeze(-1) * dt
        prev_steer = self.steer_angle
        self.steer_angle = torch.clamp(target_steer, prev_steer - max_d, prev_steer + max_d)
        self.steer_vel = (self.steer_angle - prev_steer) / dt

        self.throttle = throttle_cmd
        self.brake = brake_cmd

        ws = torch.clamp(wheel_surfaces.long(), 0, 4)
        self.last_surface = ws
        surface_grip = self.surf_grip_lut[ws]
        surface_drag = self.surf_drag_lut[ws]
        thermal_grip = torch.clamp(1.0 - 0.0022 * torch.abs(self.tire_temp - OPTIMAL_TIRE_TEMP_C), 0.82, 1.02)

        g_norm = torch.clamp(
            GRAVITY * torch.cos(grade) * torch.cos(banking) + (self.vx * self.vx) * vert_curv,
            min=0.2 * GRAVITY,
        )

        mass = self.base_mass.squeeze(-1)
        q_dyn = 0.5 * AIR_DENSITY * (self.vx * torch.abs(self.vx))
        f_down_total = torch.clamp(
            q_dyn * self.cl_a.squeeze(-1) * (1.0 + 0.4 * torch.clamp(-self.pitch, -0.08, 0.08)),
            min=0.0,
        )
        f_drag = 0.5 * AIR_DENSITY * self.aero_cd_a.squeeze(-1) * self.vx * torch.abs(self.vx)
        af = self.aero_front_frac.squeeze(-1)
        f_down_f = f_down_total * af
        f_down_r = f_down_total * (1.0 - af)

        dfz_long = (mass * self.ax_filt * self.cg_height.squeeze(-1)) / self.wheelbase.squeeze(-1)
        avg_track = 0.5 * (self.front_track.squeeze(-1) + self.rear_track.squeeze(-1))
        dfz_lat = (mass * self.ay_filt * self.cg_height.squeeze(-1)) / avg_track
        rsf = self.roll_stiffness_front.squeeze(-1)
        dfz_lat_f = dfz_lat * rsf
        dfz_lat_r = dfz_lat * (1.0 - rsf)

        fwf = self.front_weight_frac.squeeze(-1)
        fz_f_axle = mass * g_norm * fwf + f_down_f - dfz_long
        fz_r_axle = mass * g_norm * (1.0 - fwf) + f_down_r + dfz_long

        fz = torch.stack(
            [
                0.5 * fz_f_axle - dfz_lat_f,
                0.5 * fz_f_axle + dfz_lat_f,
                0.5 * fz_r_axle - dfz_lat_r,
                0.5 * fz_r_axle + dfz_lat_r,
            ],
            dim=-1,
        )
        fz = torch.clamp(fz, min=50.0)
        self.last_fz = fz

        # Gearbox & Engine RPM
        fds = self.front_drive_split.squeeze(-1)
        driven_omega = torch.where(
            fds <= 0.01,
            0.5 * (self.wheel_omega[:, 2] + self.wheel_omega[:, 3]),
            0.25 * torch.sum(self.wheel_omega, dim=-1),
        )
        g_idx = (self.gear - 1).unsqueeze(-1)
        curr_gr = self.gear_ratios.gather(1, g_idx).squeeze(-1)
        total_ratio = curr_gr * self.final_drive.squeeze(-1)
        wheel_rpm_equiv = torch.clamp(driven_omega, min=0.0) * total_ratio * (60.0 / (2.0 * math.pi))
        self.rpm = torch.clamp(
            torch.maximum(self.idle_rpm.squeeze(-1), wheel_rpm_equiv),
            min=self.idle_rpm.squeeze(-1),
            max=self.max_rpm.squeeze(-1),
        )

        # Automatic rev-matched shift
        up_mask = (self.rpm >= self.shift_rpm.squeeze(-1)) & (self.gear < self.num_gears)
        lower_idx = torch.clamp(self.gear - 2, min=0).unsqueeze(-1)
        lower_gr = self.gear_ratios.gather(1, lower_idx).squeeze(-1) * self.final_drive.squeeze(-1)
        lower_rpm = torch.clamp(driven_omega, min=0.0) * lower_gr * (60.0 / (2.0 * math.pi))
        dn_mask = (self.gear > 1) & (lower_rpm < self.shift_rpm.squeeze(-1) * 0.80) & (~up_mask)
        self.gear = self.gear + up_mask.long() - dn_mask.long()

        g_idx = (self.gear - 1).unsqueeze(-1)
        total_ratio = self.gear_ratios.gather(1, g_idx).squeeze(-1) * self.final_drive.squeeze(-1)

        frac = torch.clamp(
            (self.rpm - self.idle_rpm.squeeze(-1)) / torch.clamp(self.max_rpm.squeeze(-1) - self.idle_rpm.squeeze(-1), min=1.0),
            0.0,
            1.0,
        )
        t_curve = self.base_max_torque.squeeze(-1) * (0.68 + 0.32 * torch.sin(math.pi * frac))
        omega_eng = torch.clamp(self.rpm * (2.0 * math.pi / 60.0), min=1.0)
        t_cap = (self.base_power_kw.squeeze(-1) * 1000.0) / omega_eng
        t_eng = torch.minimum(t_curve, t_cap) * throttle_cmd
        t_eng_brake = -38.0 * (1.0 - throttle_cmd) * (self.rpm / self.max_rpm.squeeze(-1))
        t_axle = (t_eng + t_eng_brake) * total_ratio * 0.92

        t_f = 0.5 * t_axle * fds
        t_r = 0.5 * t_axle * (1.0 - fds)
        lsd = 18.0 * (self.wheel_omega[:, 2] - self.wheel_omega[:, 3])
        t_drive = torch.stack([t_f, t_f, t_r - lsd, t_r + lsd], dim=-1)

        bbf = self.brake_bias_front.squeeze(-1)
        brk_f = 0.5 * brake_cmd * self.max_brake_torque.squeeze(-1) * bbf
        brk_r = 0.5 * brake_cmd * self.max_brake_torque.squeeze(-1) * (1.0 - bbf)
        brk_req = torch.stack([brk_f, brk_f, brk_r, brk_r], dim=-1)

        zeros = torch.zeros_like(self.steer_angle)
        deltas = torch.stack([self.steer_angle, self.steer_angle, zeros, zeros], dim=-1)
        cos_d = torch.cos(deltas)
        sin_d = torch.sin(deltas)
        dt_sub = 0.5 * dt

        sum_fx_ch = torch.zeros_like(self.vx)
        sum_fy_ch = torch.zeros_like(self.vx)
        sum_mz = torch.zeros_like(self.vx)

        for _ in range(2):
            yr = self.yaw_rate.unsqueeze(-1)
            v_ix = self.vx.unsqueeze(-1) - yr * self.wheel_y
            v_iy = self.vy.unsqueeze(-1) + yr * self.wheel_x

            v_wx = v_ix * cos_d + v_iy * sin_d
            v_wy = -v_ix * sin_d + v_iy * cos_d

            v_denom = torch.clamp(torch.abs(v_wx), min=V_EPS_SLIP)
            kappa = torch.clamp((self.wheel_omega * self.wheel_radius - v_wx) / v_denom, -1.5, 1.5)
            alpha = torch.atan2(-v_wy, v_denom)

            f_wx, f_wy, util = combined_slip_forces_torch(
                kappa,
                alpha,
                fz,
                self.mu0,
                self.pacejka_b,
                self.pacejka_c,
                self.pacejka_e,
                self.load_sens,
                self.fz0,
                surface_grip,
                thermal_grip,
            )

            f_wx = f_wx - surface_drag * fz * torch.tanh(v_wx / 0.5)
            t_brk = brk_req * torch.tanh(self.wheel_omega / 1.5)
            d_omega = (t_drive - t_brk - self.wheel_radius * f_wx - 0.15 * self.wheel_omega) / self.wheel_inertia
            self.wheel_omega = torch.clamp(self.wheel_omega + d_omega * dt_sub, -50.0, 450.0)

            f_cx = f_wx * cos_d - f_wy * sin_d
            f_cy = f_wx * sin_d + f_wy * cos_d
            sum_fx_ch = sum_fx_ch + 0.5 * torch.sum(f_cx, dim=-1)
            sum_fy_ch = sum_fy_ch + 0.5 * torch.sum(f_cy, dim=-1)
            sum_mz = sum_mz + 0.5 * torch.sum(self.wheel_x * f_cy - self.wheel_y * f_cx, dim=-1)

            self.last_kappa = kappa
            self.last_alpha = alpha
            self.last_util = util

        f_grav_x = -mass * GRAVITY * torch.sin(grade) * torch.cos(heading_err)
        f_grav_y = -mass * GRAVITY * torch.sin(banking) * torch.cos(heading_err) + mass * GRAVITY * torch.sin(grade) * torch.sin(heading_err)

        ax_body = (sum_fx_ch - f_drag + f_grav_x) / mass
        ay_body = (sum_fy_ch + f_grav_y) / mass

        dvx = ax_body + self.yaw_rate * self.vy
        dvy = ay_body - self.yaw_rate * self.vx
        self.vx = torch.clamp(self.vx + dvx * dt, min=-15.0)
        self.vy = self.vy + dvy * dt

        parked = (torch.abs(self.vx) < 0.4) & (throttle_cmd < 0.05)
        self.vy = torch.where(parked, self.vy * 0.90, self.vy)
        self.yaw_rate = torch.where(parked, self.yaw_rate * 0.90, self.yaw_rate)

        self.yaw_rate = self.yaw_rate + (sum_mz / self.iz.squeeze(-1)) * dt
        self.yaw = torch.remainder(self.yaw + self.yaw_rate * dt + math.pi, 2.0 * math.pi) - math.pi

        cy = torch.cos(self.yaw)
        sy = torch.sin(self.yaw)
        self.x = self.x + (self.vx * cy - self.vy * sy) * dt
        self.y = self.y + (self.vx * sy + self.vy * cy) * dt

        prev_z = self.z
        self.z = z_surface
        self.vz = (self.z - prev_z) / dt

        self.ax_filt = 0.7 * self.ax_filt + 0.3 * ax_body
        self.ay_filt = 0.7 * self.ay_filt + 0.3 * ay_body
        self.az_g = g_norm / GRAVITY

        target_pitch = grade - 0.004 * (self.ax_filt / GRAVITY)
        target_roll = -banking + 0.012 * (self.ay_filt / GRAVITY)
        self.pitch_rate = (target_pitch - self.pitch) * 12.0
        self.roll_rate = (target_roll - self.roll) * 12.0
        self.pitch = self.pitch + self.pitch_rate * dt
        self.roll = self.roll + self.roll_rate * dt

        slip_work = (torch.abs(self.last_kappa) + torch.abs(self.last_alpha)) * torch.abs(self.vx).unsqueeze(-1) * 0.14
        cooling = 0.05 * (self.tire_temp - 32.0)
        self.tire_temp = torch.clamp(self.tire_temp + (slip_work - cooling) * dt, 25.0, 130.0)
