"""3D TrackSpline projection, LiDAR raycasting, lookahead sampling, and FIA track-limit checks."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

from apex_sim.track.schema import (
    SURFACE_ASPHALT,
    SURFACE_KERB,
    SURFACE_WALL,
    TrackData,
)

LOOKAHEAD_DISTANCES_M = (10.0, 20.0, 35.0, 55.0, 80.0, 110.0, 150.0, 200.0, 260.0, 330.0)


def _wrap_angle_np(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _wrap_angle_torch(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


class TrackSpline:
    """Dual CPU (NumPy) and GPU/CPU (PyTorch) closed 3D circuit geometry engine."""

    def __init__(self, track_data: TrackData, device: str = "cpu") -> None:
        self.data = track_data
        self.device = torch.device(device)
        self.length_m = float(track_data.length_m)
        self.ds_m = float(track_data.ds_m)

        # NumPy arrays
        self.s_np = np.asarray(track_data.s, dtype=np.float64)
        self.n_pts = len(self.s_np)
        self.points_np = np.asarray(track_data.points, dtype=np.float64)
        self.tangents_np = np.asarray(track_data.tangents, dtype=np.float64)
        self.normals_np = np.asarray(track_data.normals, dtype=np.float64)
        self.binormals_np = np.asarray(track_data.binormals, dtype=np.float64)
        self.curvature_np = np.asarray(track_data.curvature, dtype=np.float64)
        self.vert_curvature_np = np.asarray(track_data.vert_curvature, dtype=np.float64)
        self.grade_np = np.asarray(track_data.grade, dtype=np.float64)
        self.banking_np = np.asarray(track_data.banking, dtype=np.float64)
        self.w_left_np = np.asarray(track_data.w_left, dtype=np.float64)
        self.w_right_np = np.asarray(track_data.w_right, dtype=np.float64)
        self.runoff_left_np = np.asarray(track_data.runoff_left, dtype=np.float64)
        self.runoff_right_np = np.asarray(track_data.runoff_right, dtype=np.float64)
        self.runoff_type_np = np.asarray(track_data.runoff_type, dtype=np.int64)

        # Precompute per-sample kerb flags & widths for fast O(1) lookup
        self.has_kerb_left_np = np.zeros(self.n_pts, dtype=bool)
        self.has_kerb_right_np = np.zeros(self.n_pts, dtype=bool)
        self.kerb_width_left_np = np.zeros(self.n_pts, dtype=np.float64)
        self.kerb_width_right_np = np.zeros(self.n_pts, dtype=np.float64)
        for kz in track_data.kerb_zones:
            i0 = int(round(kz.s_start / self.ds_m)) % self.n_pts
            i1 = int(round(kz.s_end / self.ds_m)) % self.n_pts
            if i0 <= i1:
                idxs = np.arange(i0, i1 + 1)
            else:
                idxs = np.concatenate([np.arange(i0, self.n_pts), np.arange(0, i1 + 1)])
            if kz.side == "left":
                self.has_kerb_left_np[idxs] = True
                self.kerb_width_left_np[idxs] = np.maximum(self.kerb_width_left_np[idxs], kz.width)
            else:
                self.has_kerb_right_np[idxs] = True
                self.kerb_width_right_np[idxs] = np.maximum(self.kerb_width_right_np[idxs], kz.width)

        # Precompute 2D boundary polylines (for fast LiDAR corridor raycasting)
        # Edge placed at white-line + kerb margin (or wall on street tracks)
        edge_l = self.w_left_np + np.where(self.has_kerb_left_np, self.kerb_width_left_np * 0.5, 0.3)
        edge_r = self.w_right_np + np.where(self.has_kerb_right_np, self.kerb_width_right_np * 0.5, 0.3)
        self.left_edge_xy_np = self.points_np[:, :2] + self.normals_np[:, :2] * edge_l[:, None]
        self.right_edge_xy_np = self.points_np[:, :2] - self.normals_np[:, :2] * edge_r[:, None]

        # Checkpoint s array
        self.checkpoint_s_np = np.asarray([g.s for g in track_data.checkpoints], dtype=np.float64)
        self.n_checkpoints = len(self.checkpoint_s_np)

        # PyTorch tensors on target device
        self._init_torch_tensors(self.device)

    def _init_torch_tensors(self, device: torch.device) -> None:
        self.device = device
        self.s_t = torch.tensor(self.s_np, dtype=torch.float32, device=device)
        self.points_t = torch.tensor(self.points_np, dtype=torch.float32, device=device)
        self.tangents_t = torch.tensor(self.tangents_np, dtype=torch.float32, device=device)
        self.normals_t = torch.tensor(self.normals_np, dtype=torch.float32, device=device)
        self.curvature_t = torch.tensor(self.curvature_np, dtype=torch.float32, device=device)
        self.vert_curvature_t = torch.tensor(self.vert_curvature_np, dtype=torch.float32, device=device)
        self.grade_t = torch.tensor(self.grade_np, dtype=torch.float32, device=device)
        self.banking_t = torch.tensor(self.banking_np, dtype=torch.float32, device=device)
        self.w_left_t = torch.tensor(self.w_left_np, dtype=torch.float32, device=device)
        self.w_right_t = torch.tensor(self.w_right_np, dtype=torch.float32, device=device)
        self.runoff_left_t = torch.tensor(self.runoff_left_np, dtype=torch.float32, device=device)
        self.runoff_right_t = torch.tensor(self.runoff_right_np, dtype=torch.float32, device=device)
        self.runoff_type_t = torch.tensor(self.runoff_type_np, dtype=torch.int64, device=device)
        self.has_kerb_left_t = torch.tensor(self.has_kerb_left_np, dtype=torch.bool, device=device)
        self.has_kerb_right_t = torch.tensor(self.has_kerb_right_np, dtype=torch.bool, device=device)
        self.kerb_width_left_t = torch.tensor(self.kerb_width_left_np, dtype=torch.float32, device=device)
        self.kerb_width_right_t = torch.tensor(self.kerb_width_right_np, dtype=torch.float32, device=device)
        self.left_edge_xy_t = torch.tensor(self.left_edge_xy_np, dtype=torch.float32, device=device)
        self.right_edge_xy_t = torch.tensor(self.right_edge_xy_np, dtype=torch.float32, device=device)

    def to(self, device: str | torch.device) -> TrackSpline:
        dev = torch.device(device)
        if dev != self.device:
            self._init_torch_tensors(dev)
        return self

    def _interp_scalar_np(self, arr: np.ndarray, s: float) -> float:
        idx_f = (s % self.length_m) / self.ds_m
        i0 = int(math.floor(idx_f)) % self.n_pts
        i1 = (i0 + 1) % self.n_pts
        frac = idx_f - math.floor(idx_f)
        return float((1.0 - frac) * arr[i0] + frac * arr[i1])

    def _interp_vec_np(self, arr: np.ndarray, s: float) -> np.ndarray:
        idx_f = (s % self.length_m) / self.ds_m
        i0 = int(math.floor(idx_f)) % self.n_pts
        i1 = (i0 + 1) % self.n_pts
        frac = idx_f - math.floor(idx_f)
        return (1.0 - frac) * arr[i0] + frac * arr[i1]

    def get_pose_at_s(self, s: float) -> tuple[float, float, float, float]:
        """Return (x, y, z, yaw) along centerline at arc-length s."""
        pt = self._interp_vec_np(self.points_np, s)
        tan = self._interp_vec_np(self.tangents_np, s)
        yaw = math.atan2(tan[1], tan[0])
        return float(pt[0]), float(pt[1]), float(pt[2]), float(yaw)

    def project_point(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float = 0.0,
        prev_s: float | None = None,
        search_window_m: float = 80.0,
    ) -> dict[str, float | int | bool]:
        """Project 3D point onto the closed track spline using local-window 3D search."""
        pos = np.array([x, y, z], dtype=np.float64)
        if prev_s is None:
            dists_sq = np.sum((self.points_np - pos) ** 2, axis=1)
            i_best = int(np.argmin(dists_sq))
        else:
            half_k = max(5, int(math.ceil(search_window_m / self.ds_m)))
            center_i = int(round((prev_s % self.length_m) / self.ds_m)) % self.n_pts
            offsets = np.arange(-half_k, half_k + 1)
            cand_idx = (center_i + offsets) % self.n_pts
            dists_sq = np.sum((self.points_np[cand_idx] - pos) ** 2, axis=1)
            i_best = int(cand_idx[int(np.argmin(dists_sq))])

        # Fine projection along local tangent
        delta = pos - self.points_np[i_best]
        ds_fine = float(np.clip(np.dot(delta, self.tangents_np[i_best]), -self.ds_m, self.ds_m))
        s = float((self.s_np[i_best] + ds_fine) % self.length_m)

        pt = self._interp_vec_np(self.points_np, s)
        tan = self._interp_vec_np(self.tangents_np, s)
        norm = self._interp_vec_np(self.normals_np, s)
        norm_xy_len = math.hypot(norm[0], norm[1]) + 1e-8
        lat_offset = float(((x - pt[0]) * norm[0] + (y - pt[1]) * norm[1]) / norm_xy_len)

        track_yaw = math.atan2(tan[1], tan[0])
        heading_err = float(_wrap_angle_np(yaw - track_yaw))

        grade = self._interp_scalar_np(self.grade_np, s)
        banking = self._interp_scalar_np(self.banking_np, s)
        curvature = self._interp_scalar_np(self.curvature_np, s)
        vert_curvature = self._interp_scalar_np(self.vert_curvature_np, s)
        w_left = self._interp_scalar_np(self.w_left_np, s)
        w_right = self._interp_scalar_np(self.w_right_np, s)
        runoff_left = self._interp_scalar_np(self.runoff_left_np, s)
        runoff_right = self._interp_scalar_np(self.runoff_right_np, s)

        # Surface elevation includes lateral banking tilt
        z_surface = float(pt[2] + lat_offset * math.sin(banking))

        idx_near = int(round(s / self.ds_m)) % self.n_pts
        surface_id = self._classify_surface_np(lat_offset, idx_near, w_left, w_right)

        return {
            "s": s,
            "lat_offset": lat_offset,
            "heading_err": heading_err,
            "track_yaw": track_yaw,
            "z_surface": z_surface,
            "grade": grade,
            "banking": banking,
            "curvature": curvature,
            "vert_curvature": vert_curvature,
            "w_left": w_left,
            "w_right": w_right,
            "runoff_left": runoff_left,
            "runoff_right": runoff_right,
            "barrier_left": float(w_left + runoff_left),
            "barrier_right": float(w_right + runoff_right),
            "surface_id": int(surface_id),
        }

    def _classify_surface_np(
        self, lat_offset: float, idx_near: int, w_left: float, w_right: float
    ) -> int:
        if -w_right <= lat_offset <= w_left:
            return SURFACE_ASPHALT
        if lat_offset > w_left:
            if self.has_kerb_left_np[idx_near] and lat_offset <= w_left + self.kerb_width_left_np[idx_near]:
                return SURFACE_KERB
            if lat_offset >= w_left + self.runoff_left_np[idx_near]:
                return SURFACE_WALL
            return int(self.runoff_type_np[idx_near])
        # lat_offset < -w_right
        if self.has_kerb_right_np[idx_near] and lat_offset >= -(w_right + self.kerb_width_right_np[idx_near]):
            return SURFACE_KERB
        if lat_offset <= -(w_right + self.runoff_right_np[idx_near]):
            return SURFACE_WALL
        return int(self.runoff_type_np[idx_near])

    def _interp_torch(self, arr: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        idx_f = torch.remainder(s, self.length_m) / self.ds_m
        i0 = torch.floor(idx_f).long() % self.n_pts
        i1 = (i0 + 1) % self.n_pts
        frac = idx_f - torch.floor(idx_f)
        if arr.ndim == 2:
            frac = frac.unsqueeze(-1)
        return (1.0 - frac) * arr[i0] + frac * arr[i1]

    def project_batch_torch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        yaw: torch.Tensor,
        prev_s: torch.Tensor | None = None,
        search_window_m: float = 80.0,
    ) -> dict[str, torch.Tensor]:
        """Vectorized local-window 3D projection for batch size B on CPU or GPU."""
        pos = torch.stack([x, y, z], dim=-1)  # (B, 3)
        if prev_s is None:
            # (B, N) distance
            diff = pos.unsqueeze(1) - self.points_t.unsqueeze(0)
            dists_sq = torch.sum(diff * diff, dim=-1)
            i_best = torch.argmin(dists_sq, dim=-1)
        else:
            half_k = max(5, int(math.ceil(search_window_m / self.ds_m)))
            offsets = torch.arange(-half_k, half_k + 1, device=self.device, dtype=torch.long)
            center_i = torch.round(torch.remainder(prev_s, self.length_m) / self.ds_m).long() % self.n_pts
            cand_idx = (center_i.unsqueeze(-1) + offsets.unsqueeze(0)) % self.n_pts  # (B, W)
            cand_pts = self.points_t[cand_idx]  # (B, W, 3)
            diff = cand_pts - pos.unsqueeze(1)
            dists_sq = torch.sum(diff * diff, dim=-1)
            best_local = torch.argmin(dists_sq, dim=-1)
            i_best = cand_idx.gather(1, best_local.unsqueeze(-1)).squeeze(-1)

        delta = pos - self.points_t[i_best]
        tan_best = self.tangents_t[i_best]
        ds_fine = torch.clamp(torch.sum(delta * tan_best, dim=-1), -self.ds_m, self.ds_m)
        s = torch.remainder(self.s_t[i_best] + ds_fine, self.length_m)

        pt = self._interp_torch(self.points_t, s)
        tan = self._interp_torch(self.tangents_t, s)
        norm = self._interp_torch(self.normals_t, s)
        norm_xy_len = torch.hypot(norm[:, 0], norm[:, 1]) + 1e-8
        lat_offset = ((x - pt[:, 0]) * norm[:, 0] + (y - pt[:, 1]) * norm[:, 1]) / norm_xy_len

        track_yaw = torch.atan2(tan[:, 1], tan[:, 0])
        heading_err = _wrap_angle_torch(yaw - track_yaw)

        grade = self._interp_torch(self.grade_t, s)
        banking = self._interp_torch(self.banking_t, s)
        curvature = self._interp_torch(self.curvature_t, s)
        vert_curvature = self._interp_torch(self.vert_curvature_t, s)
        w_left = self._interp_torch(self.w_left_t, s)
        w_right = self._interp_torch(self.w_right_t, s)
        runoff_left = self._interp_torch(self.runoff_left_t, s)
        runoff_right = self._interp_torch(self.runoff_right_t, s)
        z_surface = pt[:, 2] + lat_offset * torch.sin(banking)

        idx_near = torch.round(s / self.ds_m).long() % self.n_pts
        surface_id = torch.full_like(idx_near, SURFACE_ASPHALT)
        out_left = lat_offset > w_left
        out_right = lat_offset < -w_right
        runoff_t = self.runoff_type_t[idx_near]

        on_kerb_l = out_left & self.has_kerb_left_t[idx_near] & (lat_offset <= w_left + self.kerb_width_left_t[idx_near])
        on_kerb_r = out_right & self.has_kerb_right_t[idx_near] & (lat_offset >= -(w_right + self.kerb_width_right_t[idx_near]))
        hit_wall_l = out_left & (lat_offset >= w_left + runoff_left)
        hit_wall_r = out_right & (lat_offset <= -(w_right + runoff_right))

        surface_id = torch.where(out_left | out_right, runoff_t, surface_id)
        surface_id = torch.where(on_kerb_l | on_kerb_r, torch.full_like(surface_id, SURFACE_KERB), surface_id)
        surface_id = torch.where(hit_wall_l | hit_wall_r, torch.full_like(surface_id, SURFACE_WALL), surface_id)

        return {
            "s": s,
            "lat_offset": lat_offset,
            "heading_err": heading_err,
            "track_yaw": track_yaw,
            "z_surface": z_surface,
            "grade": grade,
            "banking": banking,
            "curvature": curvature,
            "vert_curvature": vert_curvature,
            "w_left": w_left,
            "w_right": w_right,
            "runoff_left": runoff_left,
            "runoff_right": runoff_right,
            "barrier_left": w_left + runoff_left,
            "barrier_right": w_right + runoff_right,
            "surface_id": surface_id,
        }

    def sample_lookahead(
        self,
        s: float,
        distances_m: Sequence[float] = LOOKAHEAD_DISTANCES_M,
    ) -> np.ndarray:
        """Return (len(distances_m), 4) array of [curvature, grade, banking, total_width]."""
        out = np.zeros((len(distances_m), 4), dtype=np.float32)
        for idx, d in enumerate(distances_m):
            sq = (s + d) % self.length_m
            out[idx, 0] = self._interp_scalar_np(self.curvature_np, sq)
            out[idx, 1] = self._interp_scalar_np(self.grade_np, sq)
            out[idx, 2] = self._interp_scalar_np(self.banking_np, sq)
            out[idx, 3] = self._interp_scalar_np(self.w_left_np, sq) + self._interp_scalar_np(self.w_right_np, sq)
        return out

    def sample_lookahead_torch(
        self,
        s: torch.Tensor,
        distances_m: Sequence[float] = LOOKAHEAD_DISTANCES_M,
    ) -> torch.Tensor:
        """Return (B, len(distances_m), 4) tensor of [curvature, grade, banking, total_width]."""
        d_t = torch.tensor(distances_m, dtype=torch.float32, device=self.device)
        s_q = torch.remainder(s.unsqueeze(-1) + d_t.unsqueeze(0), self.length_m)  # (B, H)
        curv = self._interp_torch(self.curvature_t, s_q.reshape(-1)).reshape(s_q.shape)
        grade = self._interp_torch(self.grade_t, s_q.reshape(-1)).reshape(s_q.shape)
        bank = self._interp_torch(self.banking_t, s_q.reshape(-1)).reshape(s_q.shape)
        width = (
            self._interp_torch(self.w_left_t, s_q.reshape(-1))
            + self._interp_torch(self.w_right_t, s_q.reshape(-1))
        ).reshape(s_q.shape)
        return torch.stack([curv, grade, bank, width], dim=-1)

    def cast_lidar_rays(
        self,
        x: float,
        y: float,
        yaw: float,
        s_hint: float,
        num_rays: int = 11,
        max_range: float = 120.0,
    ) -> np.ndarray:
        """Cast 2D ray fan [-90deg, +90deg] against local corridor edges around s_hint."""
        x_t = torch.tensor([x], dtype=torch.float32, device=self.device)
        y_t = torch.tensor([y], dtype=torch.float32, device=self.device)
        yaw_t = torch.tensor([yaw], dtype=torch.float32, device=self.device)
        s_t = torch.tensor([s_hint], dtype=torch.float32, device=self.device)
        out = self.cast_lidar_batch_torch(x_t, y_t, yaw_t, s_t, num_rays=num_rays, max_range=max_range)
        return out[0].detach().cpu().numpy()

    def cast_lidar_batch_torch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        yaw: torch.Tensor,
        s_hint: torch.Tensor,
        num_rays: int = 11,
        max_range: float = 120.0,
    ) -> torch.Tensor:
        """Vectorized local-corridor raycaster (B, num_rays) in [0, max_range]."""
        bsz = x.shape[0]
        # Sample corridor every 4 m from s_hint - 20 m to s_hint + 140 m (41 points -> 40 L + 40 R segments)
        step_idx = max(1, int(round(4.0 / self.ds_m)))
        n_back = 5
        n_fwd = 36
        rel_steps = torch.arange(-n_back, n_fwd, device=self.device, dtype=torch.long) * step_idx
        base_idx = torch.round(torch.remainder(s_hint, self.length_m) / self.ds_m).long() % self.n_pts
        seg_i0 = (base_idx.unsqueeze(-1) + rel_steps.unsqueeze(0)) % self.n_pts  # (B, K)
        seg_i1 = (seg_i0 + step_idx) % self.n_pts

        p1 = torch.cat([self.left_edge_xy_t[seg_i0], self.right_edge_xy_t[seg_i0]], dim=1)  # (B, 2K, 2)
        p2 = torch.cat([self.left_edge_xy_t[seg_i1], self.right_edge_xy_t[seg_i1]], dim=1)  # (B, 2K, 2)
        seg_v = p2 - p1  # (B, S, 2)

        angles = torch.linspace(-math.pi * 0.5, math.pi * 0.5, num_rays, device=self.device)
        ray_angles = yaw.unsqueeze(-1) + angles.unsqueeze(0)  # (B, R)
        ray_d = torch.stack([torch.cos(ray_angles), torch.sin(ray_angles)], dim=-1)  # (B, R, 2)

        origin = torch.stack([x, y], dim=-1)  # (B, 2)
        q_minus_p = p1.unsqueeze(1) - origin.unsqueeze(1).unsqueeze(1)  # (B, 1, S, 2)

        # 2D cross product a x b = ax*by - ay*bx
        rd = ray_d.unsqueeze(2)  # (B, R, 1, 2)
        sv = seg_v.unsqueeze(1)  # (B, 1, S, 2)
        denom = rd[..., 0] * sv[..., 1] - rd[..., 1] * sv[..., 0]  # (B, R, S)
        t_num = q_minus_p[..., 0] * sv[..., 1] - q_minus_p[..., 1] * sv[..., 0]
        u_num = q_minus_p[..., 0] * rd[..., 1] - q_minus_p[..., 1] * rd[..., 0]

        eps = 1e-6
        valid_denom = torch.abs(denom) > eps
        safe_denom = torch.where(valid_denom, denom, torch.ones_like(denom))
        t = t_num / safe_denom
        u = u_num / safe_denom

        hit = valid_denom & (t >= 0.0) & (t <= max_range) & (u >= 0.0) & (u <= 1.0)
        dists = torch.where(hit, t, torch.full_like(t, max_range))
        min_dists = torch.min(dists, dim=-1).values
        return torch.clamp(min_dists, 0.0, max_range)

    def check_track_limits_and_cut(
        self,
        wheel_lat_offsets: Sequence[float] | np.ndarray,
        s_prev: float,
        s_curr: float,
        checkpoint_idx: int,
        w_left: float,
        w_right: float,
    ) -> dict[str, int | float | bool]:
        """Evaluate FIA 4-wheel track-limit rule, corner-cutting, and lap/checkpoint progress."""
        lat = np.asarray(wheel_lat_offsets, dtype=np.float64)
        wheels_outside_left = int(np.sum(lat > w_left))
        wheels_outside_right = int(np.sum(lat < -w_right))
        wheels_off = int(wheels_outside_left + wheels_outside_right)

        # Forward arc-length delta handling finish line wrap
        ds = s_curr - s_prev
        if ds < -0.5 * self.length_m:
            ds += self.length_m
        elif ds > 0.5 * self.length_m:
            ds -= self.length_m

        # Detect corner cut: all 4 wheels inside/outside white line on an apex or massive arc jump
        s_idx = int(round((s_curr % self.length_m) / self.ds_m)) % self.n_pts
        curv = float(self.curvature_np[s_idx])
        inside_cut = False
        if curv > 0.006 and wheels_outside_left == 4:
            inside_cut = True
        elif curv < -0.006 and wheels_outside_right == 4:
            inside_cut = True

        # Checkpoint progression
        new_cp = checkpoint_idx
        lap_completed = False
        skipped_gate = False
        if self.n_checkpoints > 0:
            next_cp = (checkpoint_idx + 1) % self.n_checkpoints
            cp_s = float(self.checkpoint_s_np[next_cp])
            # Did s cross cp_s moving forward?
            crossed = (
                (s_prev <= cp_s <= s_curr)
                if s_curr >= s_prev
                else (s_prev <= cp_s <= self.length_m or 0.0 <= cp_s <= s_curr)
            )
            if crossed and ds > 0:
                new_cp = next_cp
                if next_cp == 0 and checkpoint_idx == self.n_checkpoints - 1:
                    lap_completed = True
            # Check if finish line crossed without clearing final checkpoint
            if s_curr < s_prev and ds > 0 and checkpoint_idx < self.n_checkpoints - 1:
                skipped_gate = True

        corner_cut = bool(inside_cut or skipped_gate)
        return {
            "wheels_off": wheels_off,
            "ds": float(ds),
            "corner_cut": corner_cut,
            "new_checkpoint_idx": int(new_cp),
            "lap_completed": bool(lap_completed),
        }
