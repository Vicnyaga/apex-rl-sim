"""Single-car Gymnasium environment (CPU) and GPU-batched vectorized racing environment."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from apex_sim.env.rewards import (
    RewardConfig,
    compute_step_rewards_np,
    compute_step_rewards_torch,
)
from apex_sim.env.telemetry import (
    ACTOR_OBS_DIM,
    ACTOR_STACKED_DIM,
    CRITIC_OBS_DIM,
    FRAME_STACK,
    FrameStacker,
    TelemetryFrame,
    build_batch_obs_torch,
)
from apex_sim.physics.car_specs import CarSpec, load_car_specs
from apex_sim.physics.vehicle_cpu import VehicleCPU
from apex_sim.physics.vehicle_torch import VehicleBatchTorch
from apex_sim.track.par_solver import compute_par_lap_time
from apex_sim.track.schema import SURFACE_WALL, TrackData
from apex_sim.track.spline import TrackSpline


class ApexRacingEnv(gym.Env):
    """Single-car 50 Hz RL / interactive environment (4x 200 Hz physics substeps)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        track_id: str = "track_01",
        car_class: str = "gr4",
        assets_dir: str | Path = "assets",
        reward_cfg: RewardConfig | None = None,
        auto_shift: bool = True,
        max_steps: int = 15000,
    ) -> None:
        super().__init__()
        self.assets_dir = Path(assets_dir)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.max_steps = int(max_steps)
        self.dt_physics = 0.005
        self.substeps = 4
        self.dt_rl = self.dt_physics * self.substeps  # 0.02 s (50 Hz)

        self.all_specs = load_car_specs(self.assets_dir / "cars/car_specs.json")
        self.track_cache: dict[str, TrackSpline] = {}
        self.par_cache: dict[tuple[str, str], tuple[float, np.ndarray]] = {}

        self.observation_space = spaces.Dict(
            {
                "actor": spaces.Box(-10.0, 10.0, shape=(ACTOR_STACKED_DIM,), dtype=np.float32),
                "critic": spaces.Box(-10.0, 10.0, shape=(CRITIC_OBS_DIM,), dtype=np.float32),
            }
        )
        # [steer (-1..1), throttle (0..1), brake (0..1)]
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.auto_shift = auto_shift
        self.stacker = FrameStacker(ACTOR_OBS_DIM, FRAME_STACK)
        self.set_stage(track_id, car_class)

    def _get_track(self, track_id: str) -> TrackSpline:
        if track_id not in self.track_cache:
            td = TrackData.from_json(self.assets_dir / f"tracks/{track_id}_data.json")
            self.track_cache[track_id] = TrackSpline(td, device="cpu")
        return self.track_cache[track_id]

    def _get_par(self, track_id: str, car_class: str) -> tuple[float, np.ndarray]:
        key = (track_id, car_class)
        if key not in self.par_cache:
            sp = self._get_track(track_id)
            spec = self.all_specs[car_class]
            self.par_cache[key] = compute_par_lap_time(sp, spec.to_solver_dict())
        return self.par_cache[key]

    def set_stage(self, track_id: str, car_class: str) -> None:
        self.track_id = track_id
        self.car_class = car_class
        self.track = self._get_track(track_id)
        self.car_spec = self.all_specs[car_class]
        self.par_time_s, self.par_speed_profile = self._get_par(track_id, car_class)
        self.vehicle = VehicleCPU(self.car_spec, dt=self.dt_physics, auto_shift=self.auto_shift)
        self.reset()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        start_s = float(opts.get("start_s", 0.0)) % self.track.length_m
        start_speed = float(opts.get("speed", 0.0))

        x, y, z, yaw = self.track.get_pose_at_s(start_s)
        self.vehicle.reset(x, y, z, yaw, speed=start_speed)
        self.prev_s = start_s
        self.checkpoint_idx = 0
        self.step_count = 0
        self.lap_time_s = 0.0
        self.lap_valid = True
        self.corner_cuts_in_lap = 0
        self.off_track_steps = 0
        self.prev_brake = 0.0
        self.last_steer_cmd = 0.0
        self.completed_laps = 0
        self.best_lap_time_s: float | None = None

        frame = self._build_telemetry_frame()
        stacked_actor = self.stacker.reset(frame.to_actor_obs())
        obs = {"actor": stacked_actor, "critic": frame.to_critic_obs()}
        return obs, {"telemetry": frame.to_dict(), "frame": frame, "lap_valid": self.lap_valid}

    def _build_telemetry_frame(self) -> TelemetryFrame:
        st = self.vehicle.get_state_dict()
        proj = self.track.project_point(st["x"], st["y"], st["z"], yaw=st["yaw"], prev_s=self.prev_s)
        lidar = self.track.cast_lidar_rays(st["x"], st["y"], st["yaw"], s_hint=proj["s"])
        lookahead = self.track.sample_lookahead(proj["s"])

        wheel_xy = self.vehicle.get_wheel_world_xy()
        wheel_lats = []
        for wi in range(4):
            wp = self.track.project_point(wheel_xy[wi, 0], wheel_xy[wi, 1], st["z"], prev_s=proj["s"], search_window_m=20.0)
            wheel_lats.append(wp["lat_offset"])
        w_off = int(np.sum((np.array(wheel_lats) > proj["w_left"]) | (np.array(wheel_lats) < -proj["w_right"])))

        par_idx = int(round(proj["s"] / self.track.ds_m)) % self.track.n_pts
        par_spd = float(self.par_speed_profile[par_idx])

        return TelemetryFrame(
            x=st["x"],
            y=st["y"],
            z=st["z"],
            yaw=st["yaw"],
            pitch=st["pitch"],
            roll=st["roll"],
            vx=st["vx"],
            vy=st["vy"],
            vz=st["vz"],
            speed_ms=st["speed_ms"],
            yaw_rate=st["yaw_rate"],
            pitch_rate=st["pitch_rate"],
            roll_rate=st["roll_rate"],
            ax_g=st["ax_g"],
            ay_g=st["ay_g"],
            az_g=st["az_g"],
            steer_angle=st["steer_angle"],
            steer_cmd=self.last_steer_cmd,
            steer_vel=st["steer_vel"],
            throttle=st["throttle"],
            brake=st["brake"],
            gear=st["gear"],
            num_gears=self.car_spec.num_gears,
            rpm=st["rpm"],
            max_rpm=self.car_spec.max_rpm,
            abs_active=st["abs_active"],
            tc_active=st["tc_active"],
            wheel_omega=st["wheel_omega"],
            wheel_radius_m=self.car_spec.wheel_radius_m,
            kappa=st["kappa"],
            alpha=st["alpha"],
            fz=st["fz"],
            fz_nominal_total=self.car_spec.mass_kg * 9.81,
            util=st["util"],
            tire_temp=st["tire_temp"],
            surface=st["surface"],
            s=float(proj["s"]),
            lat_offset=float(proj["lat_offset"]),
            heading_err=float(proj["heading_err"]),
            w_left=float(proj["w_left"]),
            w_right=float(proj["w_right"]),
            wheels_off=w_off,
            curr_curvature=float(proj["curvature"]),
            curr_vert_curvature=float(proj["vert_curvature"]),
            curr_grade=float(proj["grade"]),
            curr_banking=float(proj["banking"]),
            par_speed_ms=par_spd,
            lidar=lidar,
            lookahead=lookahead,
            car_descriptor=self.car_spec.descriptor_vector(),
            wheel_spin_angle=st["wheel_spin_angle"],
        )

    def step(
        self, action: np.ndarray, shift_cmd: int = 0
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        steer_cmd = float(np.clip(action[0], -1.0, 1.0))
        throttle_cmd = float(np.clip(action[1], 0.0, 1.0))
        brake_cmd = float(np.clip(action[2], 0.0, 1.0))
        self.last_steer_cmd = steer_cmd

        # Run 4x 200 Hz physics substeps
        wheel_lats = np.zeros(4, dtype=np.float64)
        proj: dict[str, Any] = {}
        for sub_i in range(self.substeps):
            proj = self.track.project_point(
                self.vehicle.x, self.vehicle.y, self.vehicle.z, yaw=self.vehicle.yaw, prev_s=self.prev_s
            )
            wheel_xy = self.vehicle.get_wheel_world_xy()
            w_surfaces = np.zeros(4, dtype=np.int64)
            for wi in range(4):
                wp = self.track.project_point(wheel_xy[wi, 0], wheel_xy[wi, 1], self.vehicle.z, prev_s=proj["s"], search_window_m=20.0)
                w_surfaces[wi] = int(wp["surface_id"])
                wheel_lats[wi] = float(wp["lat_offset"])

            track_state = {
                "grade": proj["grade"],
                "banking": proj["banking"],
                "vert_curvature": proj["vert_curvature"],
                "heading_err": proj["heading_err"],
                "z_surface": proj["z_surface"],
                "wheel_surfaces": w_surfaces,
            }
            self.vehicle.step(steer_cmd, throttle_cmd, brake_cmd, track_state, shift_cmd=(shift_cmd if sub_i == 0 else 0))

        self.step_count += 1
        self.lap_time_s += self.dt_rl

        limits = self.track.check_track_limits_and_cut(
            wheel_lats,
            self.prev_s,
            float(proj["s"]),
            self.checkpoint_idx,
            float(proj["w_left"]),
            float(proj["w_right"]),
        )
        self.checkpoint_idx = int(limits["new_checkpoint_idx"])
        self.prev_s = float(proj["s"])

        wheels_off = int(limits["wheels_off"])
        if wheels_off >= 3:
            self.off_track_steps += 1
        if limits["corner_cut"]:
            self.lap_valid = False
            self.corner_cuts_in_lap += 1

        surface_worst = int(np.max(self.vehicle.last_surface))
        hit_wall = (
            surface_worst == SURFACE_WALL
            or float(proj["lat_offset"]) >= float(proj["barrier_left"])
            or float(proj["lat_offset"]) <= -float(proj["barrier_right"])
        )

        frame = self._build_telemetry_frame()
        total_rew, rew_comps = compute_step_rewards_np(
            cfg=self.reward_cfg,
            ds=float(limits["ds"]),
            dt_rl=self.dt_rl,
            speed_ms=frame.speed_ms,
            heading_err=frame.heading_err,
            wheels_off=wheels_off,
            surface_worst=surface_worst,
            curr_curv=frame.curr_curvature,
            near_curv=float(frame.lookahead[1, 0]),
            steer_cmd=steer_cmd,
            throttle=throttle_cmd,
            brake=brake_cmd,
            prev_brake=self.prev_brake,
            fz=frame.fz,
            kappa=frame.kappa,
            alpha=frame.alpha,
            corner_cut=bool(limits["corner_cut"]),
            hit_wall=hit_wall,
            lap_completed=bool(limits["lap_completed"]),
            lap_valid=self.lap_valid,
            lap_time_s=self.lap_time_s,
            par_time_s=self.par_time_s,
            step_count=self.step_count,
        )
        self.prev_brake = brake_cmd

        lap_done_time = None
        if limits["lap_completed"]:
            lap_done_time = self.lap_time_s
            self.completed_laps += 1
            if self.lap_valid and (self.best_lap_time_s is None or lap_done_time < self.best_lap_time_s):
                self.best_lap_time_s = lap_done_time
            self.lap_time_s = 0.0
            self.lap_valid = True
            self.corner_cuts_in_lap = 0

        terminated = bool(hit_wall or abs(frame.heading_err) > 2.4)
        truncated = bool(self.step_count >= self.max_steps)

        stacked_actor = self.stacker.push(frame.to_actor_obs())
        obs = {"actor": stacked_actor, "critic": frame.to_critic_obs()}
        info = {
            "telemetry": frame.to_dict(),
            "frame": frame,
            "rewards": rew_comps,
            "lap_valid": self.lap_valid,
            "lap_completed": bool(limits["lap_completed"]),
            "lap_time_s": lap_done_time,
            "corner_cut": bool(limits["corner_cut"]),
            "hit_wall": hit_wall,
            "par_time_s": self.par_time_s,
        }
        return obs, total_rew, terminated, truncated, info


class ApexVecRacingEnv:
    """GPU-batched parallel 50 Hz RL racing environment supporting heterogeneous stages."""

    def __init__(
        self,
        assets_dir: str | Path = "assets",
        num_envs: int = 64,
        device: str | torch.device = "cpu",
        reward_cfg: RewardConfig | None = None,
        max_steps: int = 6000,
        random_start: bool = True,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.max_steps = int(max_steps)
        self.random_start = bool(random_start)
        self.dt_physics = 0.005
        self.substeps = 4
        self.dt_rl = self.dt_physics * self.substeps

        self.all_specs = load_car_specs(self.assets_dir / "cars/car_specs.json")
        self.track_cache: dict[str, TrackSpline] = {}
        self.par_cache: dict[tuple[str, str], tuple[float, torch.Tensor]] = {}

        # Default all envs to track_01 + gr4
        self.env_track_ids = ["track_01"] * self.num_envs
        self.env_car_classes = ["gr4"] * self.num_envs
        self._load_track("track_01")

        specs_list = [self.all_specs[c] for c in self.env_car_classes]
        self.veh = VehicleBatchTorch(specs_list, device=self.device, dt=self.dt_physics)

        self.prev_s = torch.zeros(self.num_envs, device=self.device)
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.lap_time_s = torch.zeros(self.num_envs, device=self.device)
        self.lap_valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_brake = torch.zeros(self.num_envs, device=self.device)
        self.last_steer_cmd = torch.zeros(self.num_envs, device=self.device)
        self.par_time_env = torch.zeros(self.num_envs, device=self.device)
        self.dr_scale = 0.0

        self.actor_stack = torch.zeros((self.num_envs, FRAME_STACK, ACTOR_OBS_DIM), device=self.device)
        self._refresh_par_times()

    def _load_track(self, track_id: str) -> TrackSpline:
        if track_id not in self.track_cache:
            td = TrackData.from_json(self.assets_dir / f"tracks/{track_id}_data.json")
            self.track_cache[track_id] = TrackSpline(td, device=str(self.device))
        return self.track_cache[track_id]

    def _get_par(self, track_id: str, car_class: str) -> tuple[float, torch.Tensor]:
        key = (track_id, car_class)
        if key not in self.par_cache:
            sp = self._load_track(track_id)
            t_par, prof = compute_par_lap_time(sp, self.all_specs[car_class].to_solver_dict())
            self.par_cache[key] = (t_par, torch.tensor(prof, dtype=torch.float32, device=self.device))
        return self.par_cache[key]

    def _refresh_par_times(self) -> None:
        for i in range(self.num_envs):
            t_par, _ = self._get_par(self.env_track_ids[i], self.env_car_classes[i])
            self.par_time_env[i] = t_par

    def set_assignments(self, assignments: list[tuple[str, str]], dr_scale: float = 0.0) -> None:
        """Assign `(car_class, track_id)` per env (length == num_envs)."""
        assert len(assignments) == self.num_envs
        self.dr_scale = float(dr_scale)
        changed = []
        new_specs: list[CarSpec] = []
        for i, (car_cls, trk_id) in enumerate(assignments):
            self._load_track(trk_id)
            if self.env_car_classes[i] != car_cls or self.env_track_ids[i] != trk_id:
                self.env_car_classes[i] = car_cls
                self.env_track_ids[i] = trk_id
                changed.append(i)
                new_specs.append(self.all_specs[car_cls])
        if changed:
            idx_t = torch.tensor(changed, dtype=torch.long, device=self.device)
            self.veh.update_stage_specs(idx_t, new_specs)
            self._refresh_par_times()
            self.reset_envs(idx_t)

    def _group_by_track(self, env_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        groups: dict[str, list[int]] = {}
        ids = range(self.num_envs) if env_ids is None else env_ids.tolist()
        for i in ids:
            groups.setdefault(self.env_track_ids[i], []).append(i)
        return {tid: torch.tensor(idxs, dtype=torch.long, device=self.device) for tid, idxs in groups.items()}

    @torch.no_grad()
    def reset_envs(self, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        if len(env_ids) == 0:
            return self.actor_stack.reshape(self.num_envs, -1), torch.zeros((self.num_envs, CRITIC_OBS_DIM), device=self.device)

        x = torch.zeros(len(env_ids), device=self.device)
        y = torch.zeros(len(env_ids), device=self.device)
        z = torch.zeros(len(env_ids), device=self.device)
        yaw = torch.zeros(len(env_ids), device=self.device)
        s0 = torch.zeros(len(env_ids), device=self.device)
        spd = torch.zeros(len(env_ids), device=self.device)

        # Map local index inside env_ids
        pos_map = {eid: k for k, eid in enumerate(env_ids.tolist())}
        for tid, g_ids in self._group_by_track(env_ids).items():
            sp = self.track_cache[tid]
            m = len(g_ids)
            if self.random_start:
                s_rand = torch.rand(m, device=self.device) * sp.length_m
                spd_g = torch.full((m,), 18.0, device=self.device)
            else:
                s_rand = torch.zeros(m, device=self.device)
                spd_g = torch.zeros(m, device=self.device)

            pt = sp._interp_torch(sp.points_t, s_rand)
            tan = sp._interp_torch(sp.tangents_t, s_rand)
            yaw_g = torch.atan2(tan[:, 1], tan[:, 0])
            for loc_i, eid in enumerate(g_ids.tolist()):
                k = pos_map[eid]
                x[k], y[k], z[k], yaw[k] = pt[loc_i, 0], pt[loc_i, 1], pt[loc_i, 2], yaw_g[loc_i]
                s0[k] = s_rand[loc_i]
                spd[k] = spd_g[loc_i]

        self.veh.reset_envs(env_ids, x, y, z, yaw, speed=spd)
        self.veh.randomize_dynamics(env_ids, dr_scale=self.dr_scale)
        self.prev_s[env_ids] = s0
        self.step_count[env_ids] = 0
        self.lap_time_s[env_ids] = 0.0
        self.lap_valid[env_ids] = True
        self.prev_brake[env_ids] = 0.0
        self.last_steer_cmd[env_ids] = 0.0

        actor_single, critic_obs, _ = self._compute_all_obs()
        self.actor_stack[env_ids] = actor_single[env_ids].unsqueeze(1).repeat(1, FRAME_STACK, 1)
        return self.actor_stack.reshape(self.num_envs, -1), critic_obs

    def _compute_all_obs(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz = self.num_envs
        dev = self.device
        proj_all: dict[str, torch.Tensor] = {
            "s": torch.zeros(bsz, device=dev),
            "lat_offset": torch.zeros(bsz, device=dev),
            "heading_err": torch.zeros(bsz, device=dev),
            "z_surface": torch.zeros(bsz, device=dev),
            "grade": torch.zeros(bsz, device=dev),
            "banking": torch.zeros(bsz, device=dev),
            "curvature": torch.zeros(bsz, device=dev),
            "vert_curvature": torch.zeros(bsz, device=dev),
            "w_left": torch.zeros(bsz, device=dev),
            "w_right": torch.zeros(bsz, device=dev),
            "barrier_left": torch.zeros(bsz, device=dev),
            "barrier_right": torch.zeros(bsz, device=dev),
        }
        lidar_all = torch.zeros((bsz, 11), device=dev)
        lookahead_all = torch.zeros((bsz, 10, 4), device=dev)
        wheel_surf_all = torch.zeros((bsz, 4), dtype=torch.long, device=dev)
        wheels_off_all = torch.zeros(bsz, dtype=torch.long, device=dev)
        corner_cut_all = torch.zeros(bsz, dtype=torch.bool, device=dev)
        par_speed_all = torch.full((bsz,), 40.0, device=dev)

        wheel_xy = self.veh.get_wheel_world_xy()  # (B, 4, 2)
        for tid, g_ids in self._group_by_track().items():
            sp = self.track_cache[tid]
            p_g = sp.project_batch_torch(
                self.veh.x[g_ids], self.veh.y[g_ids], self.veh.z[g_ids], self.veh.yaw[g_ids], prev_s=self.prev_s[g_ids]
            )
            for k in proj_all:
                proj_all[k][g_ids] = p_g[k]
            lidar_all[g_ids] = sp.cast_lidar_batch_torch(self.veh.x[g_ids], self.veh.y[g_ids], self.veh.yaw[g_ids], p_g["s"])
            lookahead_all[g_ids] = sp.sample_lookahead_torch(p_g["s"])

            # 4 wheels surface + off-track check
            wxy = wheel_xy[g_ids]  # (G, 4, 2)
            gz = self.veh.z[g_ids].unsqueeze(-1).expand(-1, 4).reshape(-1)
            gyaw = self.veh.yaw[g_ids].unsqueeze(-1).expand(-1, 4).reshape(-1)
            gs = p_g["s"].unsqueeze(-1).expand(-1, 4).reshape(-1)
            wp = sp.project_batch_torch(wxy[..., 0].reshape(-1), wxy[..., 1].reshape(-1), gz, gyaw, prev_s=gs, search_window_m=24.0)
            w_lat = wp["lat_offset"].reshape(len(g_ids), 4)
            w_surf = wp["surface_id"].reshape(len(g_ids), 4)
            wheel_surf_all[g_ids] = w_surf

            wl = p_g["w_left"].unsqueeze(-1)
            wr = p_g["w_right"].unsqueeze(-1)
            out_l = w_lat > wl
            out_r = w_lat < -wr
            wheels_off_all[g_ids] = torch.sum(out_l | out_r, dim=-1)
            inside_cut = ((p_g["curvature"] > 0.006) & (torch.sum(out_l, dim=-1) == 4)) | (
                (p_g["curvature"] < -0.006) & (torch.sum(out_r, dim=-1) == 4)
            )
            corner_cut_all[g_ids] = inside_cut

            for eid in g_ids.tolist():
                _, prof = self._get_par(tid, self.env_car_classes[eid])
                idx_s = int(round(float(proj_all["s"][eid]) / sp.ds_m)) % sp.n_pts
                par_speed_all[eid] = prof[idx_s]

        actor_single, critic_obs = build_batch_obs_torch(
            self.veh,
            proj_all,
            lidar_all,
            lookahead_all,
            self.last_steer_cmd,
            wheels_off_all,
            par_speed_all,
        )
        extras = {
            **proj_all,
            "lookahead": lookahead_all,
            "wheel_surfaces": wheel_surf_all,
            "wheels_off": wheels_off_all,
            "corner_cut": corner_cut_all,
        }
        return actor_single, critic_obs, extras

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step all `num_envs` parallel vehicles by 1 RL step (4x 200Hz physics)."""
        steer_cmd = torch.clamp(actions[:, 0], -1.0, 1.0)
        throttle_cmd = torch.clamp(actions[:, 1], 0.0, 1.0)
        brake_cmd = torch.clamp(actions[:, 2], 0.0, 1.0)
        self.last_steer_cmd = steer_cmd

        extras: dict[str, torch.Tensor] = {}
        for _ in range(self.substeps):
            _, _, extras = self._compute_all_obs()
            self.veh.step(
                steer_cmd,
                throttle_cmd,
                brake_cmd,
                extras["grade"],
                extras["banking"],
                extras["vert_curvature"],
                extras["heading_err"],
                extras["z_surface"],
                extras["wheel_surfaces"],
            )

        actor_single, critic_obs, extras = self._compute_all_obs()
        s_curr = extras["s"]

        # Arc-length delta across finish wrap
        ds = torch.zeros(self.num_envs, device=self.device)
        lap_completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for tid, g_ids in self._group_by_track().items():
            L = self.track_cache[tid].length_m
            d_g = s_curr[g_ids] - self.prev_s[g_ids]
            wrap_fwd = d_g < (-0.5 * L)
            wrap_bwd = d_g > (0.5 * L)
            d_g = torch.where(wrap_fwd, d_g + L, d_g)
            d_g = torch.where(wrap_bwd, d_g - L, d_g)
            ds[g_ids] = d_g
            lap_completed[g_ids] = wrap_fwd & (self.step_count[g_ids] > 50)

        self.prev_s = s_curr
        self.step_count = self.step_count + 1
        self.lap_time_s = self.lap_time_s + self.dt_rl

        corner_cut = extras["corner_cut"]
        self.lap_valid = self.lap_valid & (~corner_cut)

        surf_worst = torch.max(self.veh.last_surface, dim=-1).values
        hit_wall = (
            (surf_worst == SURFACE_WALL)
            | (extras["lat_offset"] >= extras["barrier_left"])
            | (extras["lat_offset"] <= -extras["barrier_right"])
        )
        speed_ms = torch.hypot(self.veh.vx, self.veh.vy)

        rewards, rew_comps = compute_step_rewards_torch(
            cfg=self.reward_cfg,
            ds=ds,
            dt_rl=self.dt_rl,
            speed_ms=speed_ms,
            heading_err=extras["heading_err"],
            wheels_off=extras["wheels_off"],
            surface_worst=surf_worst,
            curr_curv=extras["curvature"],
            near_curv=extras["lookahead"][:, 1, 0],
            steer_cmd=steer_cmd,
            throttle=throttle_cmd,
            brake=brake_cmd,
            prev_brake=self.prev_brake,
            fz=self.veh.last_fz,
            kappa=self.veh.last_kappa,
            alpha=self.veh.last_alpha,
            corner_cut=corner_cut,
            hit_wall=hit_wall,
            lap_completed=lap_completed,
            lap_valid=self.lap_valid,
            lap_time_s=self.lap_time_s,
            par_time_s=self.par_time_env,
            step_count=self.step_count,
        )
        self.prev_brake = brake_cmd

        # Reset lap timers on lap completion
        self.lap_time_s = torch.where(lap_completed, torch.zeros_like(self.lap_time_s), self.lap_time_s)
        self.lap_valid = torch.where(lap_completed, torch.ones_like(self.lap_valid), self.lap_valid)

        terminated = hit_wall | (torch.abs(extras["heading_err"]) > 2.4)
        truncated = self.step_count >= self.max_steps
        dones = terminated | truncated

        # Update frame stack BEFORE resetting done envs (save terminal obs in info if needed)
        self.actor_stack[:, :-1, :] = self.actor_stack[:, 1:, :].clone()
        self.actor_stack[:, -1, :] = actor_single
        next_actor_stacked = self.actor_stack.reshape(self.num_envs, -1).clone()
        next_critic_obs = critic_obs.clone()

        if torch.any(dones):
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.reset_envs(done_ids)

        info = {
            "next_actor": next_actor_stacked,
            "next_critic": next_critic_obs,
            "rewards": rew_comps,
            "lap_completed": lap_completed,
            "hit_wall": hit_wall,
        }
        return (
            self.actor_stack.reshape(self.num_envs, -1),
            critic_obs,
            rewards,
            dones,
            info,
        )
