"""Single-car 200 Hz 4-wheel Pacejka vehicle dynamics engine (CPU / NumPy)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from apex_sim.physics.car_specs import CarSpec
from apex_sim.physics.pacejka import (
    SURFACE_DRAG_MAP,
    SURFACE_GRIP_MAP,
    V_EPS_SLIP,
    combined_slip_forces_np,
)

GRAVITY = 9.81
AIR_DENSITY = 1.225
OPTIMAL_TIRE_TEMP_C = 85.0


class VehicleCPU:
    """200 Hz 4-wheel Pacejka + load-transfer + aero + thermal physics for 1 car."""

    def __init__(self, car_spec: CarSpec, dt: float = 0.005, auto_shift: bool = True) -> None:
        self.spec = car_spec
        self.dt = float(dt)
        self.auto_shift = bool(auto_shift)

        # Precompute wheel offsets in chassis frame: FL, FR, RL, RR
        lf = car_spec.wheelbase_m * (1.0 - car_spec.front_weight_frac)
        lr = car_spec.wheelbase_m * car_spec.front_weight_frac
        # Wait: static Fz_front = mass*g * lr / L = mass*g * front_weight_frac => lr/L = front_weight_frac,
        # OR simply place front axle at +0.5*L and rear at -0.5*L and distribute static Fz via front_weight_frac!
        self.half_wb = 0.5 * car_spec.wheelbase_m
        self.wheel_x = np.array([self.half_wb, self.half_wb, -self.half_wb, -self.half_wb], dtype=np.float64)
        self.wheel_y = np.array(
            [
                0.5 * car_spec.front_track_m,
                -0.5 * car_spec.front_track_m,
                0.5 * car_spec.rear_track_m,
                -0.5 * car_spec.rear_track_m,
            ],
            dtype=np.float64,
        )
        # Yaw moment of inertia approx for race chassis
        self.iz = car_spec.mass_kg * (0.28 * car_spec.wheelbase_m ** 2 + 0.25 * car_spec.rear_track_m ** 2)
        self.fz0 = car_spec.mass_kg * GRAVITY * 0.25

        self.reset(0.0, 0.0, 0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, z: float, yaw: float, speed: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.yaw = float(yaw)
        self.vx = float(speed)
        self.vy = 0.0
        self.vz = 0.0
        self.yaw_rate = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.pitch_rate = 0.0
        self.roll_rate = 0.0

        self.steer_angle = 0.0
        self.steer_vel = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        self.gear = 1
        self.rpm = self.spec.idle_rpm

        w0 = float(speed) / self.spec.wheel_radius_m
        self.wheel_omega = np.full(4, w0, dtype=np.float64)
        self.wheel_spin_angle = np.zeros(4, dtype=np.float64)
        self.tire_temp = np.full(4, 65.0, dtype=np.float64)

        self.ax_filt = 0.0
        self.ay_filt = 0.0
        self.az_g = 1.0
        self.abs_active = False
        self.tc_active = False

        # Last-step telemetry cache
        self.last_fz = np.full(4, self.fz0, dtype=np.float64)
        self.last_kappa = np.zeros(4, dtype=np.float64)
        self.last_alpha = np.zeros(4, dtype=np.float64)
        self.last_util = np.zeros(4, dtype=np.float64)
        self.last_surface = np.zeros(4, dtype=np.int64)

    def get_wheel_world_xy(self) -> np.ndarray:
        """Return (4, 2) world XY positions for FL, FR, RL, RR."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        wx = self.x + self.wheel_x * cy - self.wheel_y * sy
        wy = self.y + self.wheel_x * sy + self.wheel_y * cy
        return np.column_stack([wx, wy])

    def _engine_torque(self, rpm: float) -> float:
        spec = self.spec
        rpm_c = max(spec.idle_rpm, min(rpm, spec.max_rpm))
        frac = (rpm_c - spec.idle_rpm) / max(spec.max_rpm - spec.idle_rpm, 1.0)
        # Broad racing torque plateau
        t_curve = spec.max_torque_nm * (0.68 + 0.32 * math.sin(math.pi * min(1.0, max(0.0, frac))))
        # Cap by peak_power_kw
        omega_eng = rpm_c * (2.0 * math.pi / 60.0)
        t_power_cap = (spec.peak_power_kw * 1000.0) / max(omega_eng, 1.0)
        return min(t_curve, t_power_cap)

    def step(
        self,
        steer_cmd: float,
        throttle_cmd: float,
        brake_cmd: float,
        track_state: dict[str, Any],
        shift_cmd: int = 0,
    ) -> dict[str, Any]:
        """Advance vehicle physics by dt (default 0.005 s = 200 Hz)."""
        spec = self.spec
        dt = self.dt

        steer_cmd = float(np.clip(steer_cmd, -1.0, 1.0))
        throttle_cmd = float(np.clip(throttle_cmd, 0.0, 1.0))
        brake_cmd = float(np.clip(brake_cmd, 0.0, 1.0))

        # Rate-limited steering rack
        target_steer = steer_cmd * spec.max_steer_rad
        max_d_steer = spec.steer_rate_rad_s * dt
        prev_steer = self.steer_angle
        self.steer_angle = float(np.clip(target_steer, prev_steer - max_d_steer, prev_steer + max_d_steer))
        self.steer_vel = (self.steer_angle - prev_steer) / dt

        self.throttle = throttle_cmd
        self.brake = brake_cmd

        # Track surface & geometry
        grade = float(track_state.get("grade", 0.0))
        banking = float(track_state.get("banking", 0.0))
        vert_curv = float(track_state.get("vert_curvature", 0.0))
        heading_err = float(track_state.get("heading_err", 0.0))

        wheel_surfaces = np.asarray(track_state.get("wheel_surfaces", [0, 0, 0, 0]), dtype=np.int64)
        wheel_surfaces = np.clip(wheel_surfaces, 0, 4)
        self.last_surface = wheel_surfaces
        surface_grip = np.array([SURFACE_GRIP_MAP[int(s)] for s in wheel_surfaces], dtype=np.float64)
        surface_drag = np.array([SURFACE_DRAG_MAP[int(s)] for s in wheel_surfaces], dtype=np.float64)

        # Tire thermal grip window (peaks around 85 C)
        thermal_grip = np.clip(1.0 - 0.0022 * np.abs(self.tire_temp - OPTIMAL_TIRE_TEMP_C), 0.82, 1.02)

        # Effective normal gravity including hill crest unloading / compression
        g_norm = max(
            0.2 * GRAVITY,
            GRAVITY * math.cos(grade) * math.cos(banking) + (self.vx * self.vx) * vert_curv,
        )

        # Aerodynamic downforce & drag
        q_dyn = 0.5 * AIR_DENSITY * (self.vx * abs(self.vx))
        f_down_total = max(0.0, q_dyn * spec.aero_cl_a * (1.0 + 0.4 * np.clip(-self.pitch, -0.08, 0.08)))
        f_drag = 0.5 * AIR_DENSITY * spec.aero_cd_a * self.vx * abs(self.vx)
        f_down_f = f_down_total * spec.aero_front_frac
        f_down_r = f_down_total * (1.0 - spec.aero_front_frac)

        # Dynamic longitudinal & lateral weight transfer
        dfz_long = (spec.mass_kg * self.ax_filt * spec.cg_height_m) / spec.wheelbase_m
        avg_track = 0.5 * (spec.front_track_m + spec.rear_track_m)
        dfz_lat = (spec.mass_kg * self.ay_filt * spec.cg_height_m) / avg_track
        dfz_lat_f = dfz_lat * spec.roll_stiffness_front
        dfz_lat_r = dfz_lat * (1.0 - spec.roll_stiffness_front)

        fz_f_axle = spec.mass_kg * g_norm * spec.front_weight_frac + f_down_f - dfz_long
        fz_r_axle = spec.mass_kg * g_norm * (1.0 - spec.front_weight_frac) + f_down_r + dfz_long
        fz = np.array(
            [
                0.5 * fz_f_axle - dfz_lat_f,
                0.5 * fz_f_axle + dfz_lat_f,
                0.5 * fz_r_axle - dfz_lat_r,
                0.5 * fz_r_axle + dfz_lat_r,
            ],
            dtype=np.float64,
        )
        fz = np.maximum(fz, 50.0)
        self.last_fz = fz

        # Gearbox & Engine RPM
        driven_omega = (
            0.5 * (self.wheel_omega[2] + self.wheel_omega[3])
            if spec.front_drive_split <= 0.01
            else 0.25 * float(np.sum(self.wheel_omega))
        )
        total_ratio = spec.gear_ratios[self.gear - 1] * spec.final_drive
        wheel_rpm_equiv = max(0.0, driven_omega) * total_ratio * (60.0 / (2.0 * math.pi))
        self.rpm = float(np.clip(max(spec.idle_rpm, wheel_rpm_equiv), spec.idle_rpm, spec.max_rpm))

        if self.auto_shift:
            if self.rpm >= spec.shift_rpm and self.gear < spec.num_gears:
                self.gear += 1
            elif self.gear > 1:
                lower_ratio = spec.gear_ratios[self.gear - 2] * spec.final_drive
                lower_rpm = max(0.0, driven_omega) * lower_ratio * (60.0 / (2.0 * math.pi))
                if lower_rpm < spec.shift_rpm * 0.80:
                    self.gear -= 1
        elif shift_cmd != 0:
            self.gear = int(np.clip(self.gear + shift_cmd, 1, spec.num_gears))

        total_ratio = spec.gear_ratios[self.gear - 1] * spec.final_drive
        t_eng = self._engine_torque(self.rpm) * throttle_cmd
        # Mild engine braking when off throttle
        t_eng_brake = -38.0 * (1.0 - throttle_cmd) * (self.rpm / spec.max_rpm)
        t_axle_total = (t_eng + t_eng_brake) * total_ratio * 0.92

        # Optional TC
        self.tc_active = False
        if spec.tc_enabled and throttle_cmd > 0.2 and np.max(self.last_kappa[2:]) > 0.14:
            t_axle_total *= 0.55
            self.tc_active = True

        t_drive = np.array(
            [
                0.5 * t_axle_total * spec.front_drive_split,
                0.5 * t_axle_total * spec.front_drive_split,
                0.5 * t_axle_total * (1.0 - spec.front_drive_split),
                0.5 * t_axle_total * (1.0 - spec.front_drive_split),
            ],
            dtype=np.float64,
        )
        # LSD torque equalization between L/R
        t_drive[2] -= 18.0 * (self.wheel_omega[2] - self.wheel_omega[3])
        t_drive[3] += 18.0 * (self.wheel_omega[2] - self.wheel_omega[3])

        # Brake torque distribution + optional ABS
        brk_f = 0.5 * brake_cmd * spec.max_brake_torque_nm * spec.brake_bias_front
        brk_r = 0.5 * brake_cmd * spec.max_brake_torque_nm * (1.0 - spec.brake_bias_front)
        brk_req = np.array([brk_f, brk_f, brk_r, brk_r], dtype=np.float64)
        self.abs_active = False
        if spec.abs_enabled and brake_cmd > 0.2 and np.min(self.last_kappa) < -0.14:
            brk_req *= 0.60
            self.abs_active = True

        # 2x 400 Hz wheel/tire substeps for crisp numerical stability at 0 km/h & lockup
        deltas = np.array([self.steer_angle, self.steer_angle, 0.0, 0.0], dtype=np.float64)
        cos_d = np.cos(deltas)
        sin_d = np.sin(deltas)
        dt_sub = 0.5 * dt
        sum_fx_ch = 0.0
        sum_fy_ch = 0.0
        sum_mz = 0.0

        for _ in range(2):
            v_ix = self.vx - self.yaw_rate * self.wheel_y
            v_iy = self.vy + self.yaw_rate * self.wheel_x

            v_wx = v_ix * cos_d + v_iy * sin_d
            v_wy = -v_ix * sin_d + v_iy * cos_d

            v_denom = np.maximum(np.abs(v_wx), V_EPS_SLIP)
            kappa = np.clip((self.wheel_omega * spec.wheel_radius_m - v_wx) / v_denom, -1.5, 1.5)
            alpha = np.arctan2(-v_wy, v_denom)

            f_wx, f_wy, util = combined_slip_forces_np(
                kappa,
                alpha,
                fz,
                spec.tire_mu0,
                spec.pacejka_b,
                spec.pacejka_c,
                spec.pacejka_e,
                spec.load_sensitivity,
                self.fz0,
                surface_grip,
                thermal_grip,
            )

            # Rolling resistance
            f_wx -= surface_drag * fz * np.tanh(v_wx / 0.5)

            # Smooth brake torque opposing wheel rotation
            t_brk = brk_req * np.tanh(self.wheel_omega / 1.5)
            d_omega = (t_drive - t_brk - spec.wheel_radius_m * f_wx - 0.15 * self.wheel_omega) / spec.wheel_inertia_kgm2
            self.wheel_omega = np.clip(self.wheel_omega + d_omega * dt_sub, -50.0, 450.0)
            self.wheel_spin_angle = (self.wheel_spin_angle + self.wheel_omega * dt_sub) % (2.0 * math.pi)

            f_cx = f_wx * cos_d - f_wy * sin_d
            f_cy = f_wx * sin_d + f_wy * cos_d
            sum_fx_ch += 0.5 * float(np.sum(f_cx))
            sum_fy_ch += 0.5 * float(np.sum(f_cy))
            sum_mz += 0.5 * float(np.sum(self.wheel_x * f_cy - self.wheel_y * f_cx))

            self.last_kappa = kappa
            self.last_alpha = alpha
            self.last_util = util

        # Gravity projections onto chassis frame from track grade & banking
        # Longitudinal grade opposes +vx when heading_err ~ 0; lateral banking pulls sideways
        f_grav_x = -spec.mass_kg * GRAVITY * math.sin(grade) * math.cos(heading_err)
        f_grav_y = -spec.mass_kg * GRAVITY * math.sin(banking) * math.cos(heading_err) + spec.mass_kg * GRAVITY * math.sin(grade) * math.sin(heading_err)

        ax_body = (sum_fx_ch - f_drag + f_grav_x) / spec.mass_kg
        ay_body = (sum_fy_ch + f_grav_y) / spec.mass_kg

        # Chassis velocities & yaw integration (with Coriolis coupling r*vy, -r*vx)
        dvx = ax_body + self.yaw_rate * self.vy
        dvy = ay_body - self.yaw_rate * self.vx
        self.vx = max(-15.0, self.vx + dvx * dt)
        self.vy = self.vy + dvy * dt
        # Low-speed lateral damping to prevent micro-drift when parked
        if abs(self.vx) < 0.4 and throttle_cmd < 0.05:
            self.vy *= 0.90
            self.yaw_rate *= 0.90

        self.yaw_rate += (sum_mz / self.iz) * dt
        self.yaw = (self.yaw + self.yaw_rate * dt + math.pi) % (2.0 * math.pi) - math.pi

        # World XY integration
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        vx_world = self.vx * cy - self.vy * sy
        vy_world = self.vx * sy + self.vy * cy
        self.x += vx_world * dt
        self.y += vy_world * dt

        # Snap vertical height to track surface + update chassis pitch/roll
        prev_z = self.z
        self.z = float(track_state.get("z_surface", self.z))
        self.vz = (self.z - prev_z) / dt

        # Filtered G-forces for smooth load transfer & telemetry
        self.ax_filt = 0.7 * self.ax_filt + 0.3 * ax_body
        self.ay_filt = 0.7 * self.ay_filt + 0.3 * ay_body
        self.az_g = g_norm / GRAVITY

        target_pitch = grade - 0.004 * (self.ax_filt / GRAVITY)
        target_roll = -banking + 0.012 * (self.ay_filt / GRAVITY)
        self.pitch_rate = (target_pitch - self.pitch) * 12.0
        self.roll_rate = (target_roll - self.roll) * 12.0
        self.pitch += self.pitch_rate * dt
        self.roll += self.roll_rate * dt

        # Tire thermal update (heat from friction work, cooling toward ambient 32 C)
        slip_work = (np.abs(self.last_kappa) + np.abs(self.last_alpha)) * abs(self.vx) * 0.14
        cooling = 0.05 * (self.tire_temp - 32.0)
        self.tire_temp = np.clip(self.tire_temp + (slip_work - cooling) * dt, 25.0, 130.0)

        return self.get_state_dict()

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
            "vx": self.vx,
            "vy": self.vy,
            "vz": self.vz,
            "speed_ms": math.hypot(self.vx, self.vy),
            "yaw_rate": self.yaw_rate,
            "pitch_rate": self.pitch_rate,
            "roll_rate": self.roll_rate,
            "ax_g": self.ax_filt / GRAVITY,
            "ay_g": self.ay_filt / GRAVITY,
            "az_g": self.az_g,
            "steer_angle": self.steer_angle,
            "steer_vel": self.steer_vel,
            "throttle": self.throttle,
            "brake": self.brake,
            "gear": self.gear,
            "rpm": self.rpm,
            "wheel_omega": self.wheel_omega.copy(),
            "wheel_spin_angle": self.wheel_spin_angle.copy(),
            "kappa": self.last_kappa.copy(),
            "alpha": self.last_alpha.copy(),
            "fz": self.last_fz.copy(),
            "util": self.last_util.copy(),
            "tire_temp": self.tire_temp.copy(),
            "surface": self.last_surface.copy(),
            "abs_active": self.abs_active,
            "tc_active": self.tc_active,
        }
