"""Tests for the 10 FIA Grade 1 tracks, 3D spline projection, Figure-8 overpass, LiDAR, and par solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from apex_sim.track.par_solver import compute_par_lap_time
from apex_sim.track.schema import TrackData
from apex_sim.track.spline import TrackSpline
from blender_gen.track_blueprints import (
    TRACK_REGISTRY,
    generate_all_track_data,
    verify_track_clearance,
)


@pytest.fixture(scope="module")
def generated_tracks(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TrackData]:
    out_dir = tmp_path_factory.mktemp("tracks")
    paths = generate_all_track_data(out_dir)
    return {p.stem.replace("_data", ""): TrackData.from_json(p) for p in paths}


def test_all_10_tracks_generate_and_meet_specs(generated_tracks: dict[str, TrackData]) -> None:
    assert len(generated_tracks) == 10
    for meta in TRACK_REGISTRY:
        td = generated_tracks[meta.track_id]
        pts = np.asarray(td.points)
        # Closed loop check (start to end step <= 3.0 m)
        seam_dist = float(np.linalg.norm(pts[0] - pts[-1]))
        assert seam_dist < 3.0, f"{meta.track_id} seam gap too large: {seam_dist}"

        # Clearance / non-self-intersection
        ok, min_clear = verify_track_clearance(td)
        assert ok, f"{meta.track_id} failed clearance check: {min_clear}"

        # Length within 5% of target
        assert abs(td.length_m - meta.target_length_m) / meta.target_length_m < 0.05

    # Track 10 Nordschleife specific requirements
    t10 = generated_tracks["track_10"]
    assert 19500.0 <= t10.length_m <= 22000.0
    assert t10.num_corners >= 73
    z10 = np.asarray(t10.points)[:, 2]
    assert float(z10.max() - z10.min()) >= 250.0


def test_finish_seam_wrap_projection(generated_tracks: dict[str, TrackData]) -> None:
    sp = TrackSpline(generated_tracks["track_01"])
    s_before = sp.length_m - 2.0
    x0, y0, z0, yaw0 = sp.get_pose_at_s(s_before)
    x1, y1, z1, yaw1 = sp.get_pose_at_s(2.0)

    p0 = sp.project_point(x0, y0, z0, yaw=yaw0, prev_s=s_before)
    p1 = sp.project_point(x1, y1, z1, yaw=yaw1, prev_s=p0["s"])
    res = sp.check_track_limits_and_cut([0.0, 0.0, 0.0, 0.0], p0["s"], p1["s"], sp.n_checkpoints - 1, p1["w_left"], p1["w_right"])
    assert math.isclose(res["ds"], 4.0, abs_tol=0.35)
    assert res["lap_completed"] is True


def test_track08_figure8_overpass_disambiguation(generated_tracks: dict[str, TrackData]) -> None:
    sp8 = TrackSpline(generated_tracks["track_08"])
    pts = sp8.points_np
    # Find sample pair close in XY (< 15 m) but separated in Z (>= 7.0 m)
    best_pair = None
    for i in range(0, sp8.n_pts, 4):
        dxy = np.hypot(pts[:, 0] - pts[i, 0], pts[:, 1] - pts[i, 1])
        dz = np.abs(pts[:, 2] - pts[i, 2])
        cand = np.where((dxy < 12.0) & (dz >= 7.0))[0]
        if len(cand) > 0:
            j = int(cand[0])
            best_pair = (i, j)
            break

    assert best_pair is not None, "Track 08 must have a 3D overpass crossing with >= 7 m clearance"
    i_low, i_high = best_pair
    if pts[i_low, 2] > pts[i_high, 2]:
        i_low, i_high = i_high, i_low

    s_low_true = float(sp8.s_np[i_low])
    s_high_true = float(sp8.s_np[i_high])
    p_low = sp8.project_point(pts[i_low, 0], pts[i_low, 1], pts[i_low, 2], prev_s=s_low_true - 6.0)
    p_high = sp8.project_point(pts[i_high, 0], pts[i_high, 1], pts[i_high, 2], prev_s=s_high_true - 6.0)
    assert abs(p_low["s"] - s_low_true) < 5.0
    assert abs(p_high["s"] - s_high_true) < 5.0
    assert abs(p_low["s"] - p_high["s"]) > 200.0


def test_torch_batch_projection_lidar_and_lookahead(generated_tracks: dict[str, TrackData]) -> None:
    sp = TrackSpline(generated_tracks["track_04"])
    test_s = [100.0, 1200.0, 3400.0]
    xs, ys, zs, yaws, prev_s = [], [], [], [], []
    cpu_proj = []
    for sv in test_s:
        x, y, z, yaw = sp.get_pose_at_s(sv)
        xs.append(x + 1.2)
        ys.append(y - 0.5)
        zs.append(z)
        yaws.append(yaw + 0.05)
        prev_s.append(sv - 4.0)
        cpu_proj.append(sp.project_point(xs[-1], ys[-1], zs[-1], yaw=yaws[-1], prev_s=prev_s[-1]))

    b_proj = sp.project_batch_torch(
        torch.tensor(xs, dtype=torch.float32),
        torch.tensor(ys, dtype=torch.float32),
        torch.tensor(zs, dtype=torch.float32),
        torch.tensor(yaws, dtype=torch.float32),
        prev_s=torch.tensor(prev_s, dtype=torch.float32),
    )
    for k, cp in enumerate(cpu_proj):
        assert abs(float(b_proj["s"][k]) - cp["s"]) < 1e-2
        assert abs(float(b_proj["lat_offset"][k]) - cp["lat_offset"]) < 1e-2
        assert abs(float(b_proj["curvature"][k]) - cp["curvature"]) < 1e-4

    rays = sp.cast_lidar_rays(xs[0], ys[0], yaws[0], s_hint=float(b_proj["s"][0]))
    assert rays.shape == (11,)
    assert np.all(np.isfinite(rays))
    assert np.all((rays >= 0.0) & (rays <= 120.0))

    la = sp.sample_lookahead(float(b_proj["s"][0]))
    assert la.shape == (10, 4)
    assert np.all(np.isfinite(la))


def test_par_solver_returns_finite_competitive_time(generated_tracks: dict[str, TrackData]) -> None:
    sp = TrackSpline(generated_tracks["track_01"])
    gr4 = {"mass_kg": 1380.0, "peak_power_kw": 298.0, "tire_mu0": 1.32, "aero_cl_a": 0.80, "aero_cd_a": 0.90}
    gr1 = {"mass_kg": 910.0, "peak_power_kw": 708.0, "tire_mu0": 1.95, "aero_cl_a": 6.20, "aero_cd_a": 1.05}
    t_gr4, prof_gr4 = compute_par_lap_time(sp, gr4)
    t_gr1, prof_gr1 = compute_par_lap_time(sp, gr1)
    assert 60.0 < t_gr4 < 180.0
    assert 40.0 < t_gr1 < t_gr4
    assert prof_gr4.shape == (sp.n_pts,)
    assert np.all(prof_gr1 >= prof_gr4 - 1.0)
