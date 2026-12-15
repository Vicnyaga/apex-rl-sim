"""Parametric 3D blueprints for all 10 FIA Grade 1 circuits (Tracks 01 -> 10)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.interpolate import CubicSpline

from apex_sim.track.schema import (
    SURFACE_GRASS,
    SURFACE_GRAVEL,
    SURFACE_WALL,
    CheckpointGate,
    KerbZone,
    TrackData,
)


@dataclass(frozen=True)
class TrackMeta:
    track_id: str
    name: str
    difficulty: int
    target_length_m: float
    is_figure8: bool
    is_street: bool
    description: str


TRACK_REGISTRY: list[TrackMeta] = [
    TrackMeta("track_01", "Autodromo Velocita", 1, 4200.0, False, False, "High-speed FIA Grade 1 ring with sweeping turns and two heavy braking zones."),
    TrackMeta("track_02", "Circuito del Club", 2, 4500.0, False, False, "Technical club GP circuit with tight hairpins and double-apex corners."),
    TrackMeta("track_03", "Chicane Park", 3, 4800.0, False, False, "Rhythmic chicanes, S-curve transitions, and kerb-riding discipline."),
    TrackMeta("track_04", "Grand Prix Sud", 4, 5300.0, False, False, "Modern FIA GP with 1.1 km main straight into decreasing-radius T1 and +/-18 m elevation."),
    TrackMeta("track_05", "Silvercrest International", 5, 5700.0, False, False, "High-speed aero circuit with Maggotts-Becketts-style esses and flat-out kinks."),
    TrackMeta("track_06", "Montagna Circuit", 6, 5500.0, False, False, "Mountainous circuit with +/-45 m elevation, blind crests, and downhill hairpins."),
    TrackMeta("track_07", "Ardennes Forest GP", 7, 6900.0, False, False, "Spa-tier high-speed forest GP with uphill compression and +/-90 m elevation."),
    TrackMeta("track_08", "Suzukaze Figure-8", 8, 5800.0, True, False, "True figure-8 overpass circuit with relentless S-curves and 130R sweeper."),
    TrackMeta("track_09", "Port Azur Street GP", 9, 4100.0, False, True, "Wall-lined street circuit with 9.5 m narrow sections and zero runoff."),
    TrackMeta("track_10", "Grune Holle Nord", 10, 20800.0, False, False, "Nordschleife-class 20.8 km mountain endurance circuit with 73+ corners and +/-300 m elevation."),
]


def count_corners(curvature: np.ndarray, ds_m: float, thresh: float = 0.0038, min_sep_m: float = 28.0) -> int:
    """Count distinct corners (signed curvature peaks exceeding thresh)."""
    n = len(curvature)
    min_sep_idx = max(1, int(round(min_sep_m / ds_m)))
    corners = 0
    last_idx = -min_sep_idx
    last_sign = 0
    in_turn = False
    turn_sign = 0
    turn_peak = 0.0
    turn_peak_idx = 0

    for i in range(n):
        k = float(curvature[i])
        ak = abs(k)
        sgn = 1 if k >= 0 else -1
        if ak >= thresh:
            if not in_turn:
                in_turn = True
                turn_sign = sgn
                turn_peak = ak
                turn_peak_idx = i
            elif sgn == turn_sign:
                if ak > turn_peak:
                    turn_peak = ak
                    turn_peak_idx = i
            else:
                # Sign flipped directly (S-curve / chicane): close previous turn
                if (turn_peak_idx - last_idx >= min_sep_idx) or (turn_sign != last_sign):
                    corners += 1
                    last_idx = turn_peak_idx
                    last_sign = turn_sign
                turn_sign = sgn
                turn_peak = ak
                turn_peak_idx = i
        else:
            if in_turn:
                if (turn_peak_idx - last_idx >= min_sep_idx) or (turn_sign != last_sign):
                    corners += 1
                    last_idx = turn_peak_idx
                    last_sign = turn_sign
                in_turn = False
    if in_turn:
        if (turn_peak_idx - last_idx >= min_sep_idx) or (turn_sign != last_sign):
            corners += 1
    return corners


def verify_track_clearance(data: TrackData, min_margin_m: float = 4.0) -> tuple[bool, float]:
    """Verify non-adjacent segments do not self-intersect in 3D (allows Figure-8 overpass vertical clearance)."""
    pts = np.asarray(data.points, dtype=np.float64)
    w_l = np.asarray(data.w_left, dtype=np.float64)
    w_r = np.asarray(data.w_right, dtype=np.float64)
    n = len(pts)
    ds = data.ds_m
    skip_idx = max(10, int(round(120.0 / ds)))

    # Stride by 2 samples (4 m) for fast O(N^2) check even on 20.8 km Track 10
    stride = 2
    sub = pts[::stride]
    m = len(sub)
    skip_sub = max(5, skip_idx // stride)
    min_clearance = 1e9

    for i in range(m):
        diffs = sub - sub[i]
        d3 = np.sqrt(np.sum(diffs * diffs, axis=1))
        # Mask cyclic neighborhood within +/- skip_sub
        idx = np.arange(m)
        cyc = np.minimum(np.abs(idx - i), m - np.abs(idx - i))
        d3[cyc <= skip_sub] = 1e9
        j = int(np.argmin(d3))
        req = w_l[i * stride] + w_r[i * stride] + min_margin_m
        # For Figure-8 overpass, vertical clearance >= 7.0 m is valid even if XY crosses
        if data.is_figure8 and abs(sub[i, 2] - sub[j, 2]) >= 7.0:
            continue
        clearance = float(d3[j] - req)
        if clearance < min_clearance:
            min_clearance = clearance

    return (min_clearance >= 0.0), float(min_clearance)


def _resample_periodic_track(
    meta: TrackMeta,
    ctrl_pts: np.ndarray,
    ctrl_bank: np.ndarray,
    ctrl_w_left: np.ndarray,
    ctrl_w_right: np.ndarray,
    ctrl_runoff: np.ndarray,
    ctrl_runoff_type: np.ndarray,
    ds_m: float = 2.0,
    scale_xy_to_target: bool = True,
) -> TrackData:
    """Fit periodic cubic splines through control points and resample uniformly at ds_m."""
    # Close loop by appending first control point
    pts_closed = np.vstack([ctrl_pts, ctrl_pts[0:1]])
    bank_closed = np.append(ctrl_bank, ctrl_bank[0])
    wl_closed = np.append(ctrl_w_left, ctrl_w_left[0])
    wr_closed = np.append(ctrl_w_right, ctrl_w_right[0])
    ro_closed = np.append(ctrl_runoff, ctrl_runoff[0])
    rot_closed = np.append(ctrl_runoff_type, ctrl_runoff_type[0])

    seg_lens = np.linalg.norm(np.diff(pts_closed, axis=0), axis=1)
    u_raw = np.concatenate([[0.0], np.cumsum(seg_lens)])
    u_raw /= u_raw[-1]

    cs_x = CubicSpline(u_raw, pts_closed[:, 0], bc_type="periodic")
    cs_y = CubicSpline(u_raw, pts_closed[:, 1], bc_type="periodic")
    cs_z = CubicSpline(u_raw, pts_closed[:, 2], bc_type="periodic")
    cs_bank = CubicSpline(u_raw, bank_closed, bc_type="periodic")
    cs_wl = CubicSpline(u_raw, wl_closed, bc_type="periodic")
    cs_wr = CubicSpline(u_raw, wr_closed, bc_type="periodic")
    cs_ro = CubicSpline(u_raw, ro_closed, bc_type="periodic")

    # Fine sample to measure true arc length
    n_fine = max(4000, int(meta.target_length_m * 2))
    u_fine = np.linspace(0.0, 1.0, n_fine, endpoint=False)
    p_fine = np.column_stack([cs_x(u_fine), cs_y(u_fine), cs_z(u_fine)])
    dp = np.diff(np.vstack([p_fine, p_fine[0:1]]), axis=0)
    s_fine = np.concatenate([[0.0], np.cumsum(np.linalg.norm(dp, axis=1))])
    raw_len = float(s_fine[-1])

    if scale_xy_to_target and abs(raw_len - meta.target_length_m) > 20.0:
        xy_scale = meta.target_length_m / raw_len
        pts_scaled = ctrl_pts.copy()
        pts_scaled[:, 0] *= xy_scale
        pts_scaled[:, 1] *= xy_scale
        return _resample_periodic_track(
            meta,
            pts_scaled,
            ctrl_bank,
            ctrl_w_left,
            ctrl_w_right,
            ctrl_runoff,
            ctrl_runoff_type,
            ds_m=ds_m,
            scale_xy_to_target=False,
        )

    n_samples = max(200, int(round(raw_len / ds_m)))
    actual_ds = raw_len / n_samples
    s_targets = np.arange(n_samples, dtype=np.float64) * actual_ds

    u_periodic = np.linspace(0.0, 1.0, n_fine + 1, endpoint=True)
    u_uniform = np.interp(s_targets, s_fine, u_periodic) % 1.0

    pts = np.column_stack([cs_x(u_uniform), cs_y(u_uniform), cs_z(u_uniform)])
    bank = np.clip(cs_bank(u_uniform), -0.32, 0.32)
    w_left = np.clip(cs_wl(u_uniform), 4.5, 9.0)
    w_right = np.clip(cs_wr(u_uniform), 4.5, 9.0)
    runoff = np.clip(cs_ro(u_uniform), 0.5, 18.0)

    # Nearest control runoff type
    idx_ctrl = np.clip(np.searchsorted(u_raw[:-1], u_uniform, side="right") - 1, 0, len(ctrl_runoff_type) - 1)
    runoff_type = ctrl_runoff_type[idx_ctrl].astype(int)

    # Derivatives via central finite differences on periodic uniform arc-length samples
    p_prev = np.roll(pts, 1, axis=0)
    p_next = np.roll(pts, -1, axis=0)
    d1 = (p_next - p_prev) / (2.0 * actual_ds)
    d1_norm = np.linalg.norm(d1, axis=1, keepdims=True) + 1e-9
    tangents = d1 / d1_norm

    d2 = (p_next - 2.0 * pts + p_prev) / (actual_ds * actual_ds)

    # Horizontal signed curvature in XY plane: (tx*d2y - ty*d2x) / (tx^2 + ty^2)^(3/2)
    tx, ty, tz = tangents[:, 0], tangents[:, 1], tangents[:, 2]
    horiz_speed = np.hypot(tx, ty) + 1e-9
    curvature = (tx * d2[:, 1] - ty * d2[:, 0]) / (horiz_speed ** 3)

    # Grade angle & vertical curvature
    grade = np.arcsin(np.clip(tz, -0.45, 0.45))
    vert_curvature = d2[:, 2]

    # Leftward road-plane normal & upward binormal incorporating banking
    # Flat left normal in XY: (-ty, tx, 0) / hypot(tx, ty)
    flat_left = np.column_stack([-ty / horiz_speed, tx / horiz_speed, np.zeros_like(tx)])
    flat_up = np.cross(tangents, flat_left)
    flat_up /= np.linalg.norm(flat_up, axis=1, keepdims=True) + 1e-9

    cos_b = np.cos(bank)[:, None]
    sin_b = np.sin(bank)[:, None]
    normals = flat_left * cos_b + flat_up * sin_b
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    binormals = np.cross(tangents, normals)
    binormals /= np.linalg.norm(binormals, axis=1, keepdims=True) + 1e-9

    # Ensure banking matches track coordinate sign (+ banking = left higher => normals[:, 2] > 0)
    # Check: if bank > 0, normals = flat_left*cos + flat_up*sin -> z component > 0. Good!

    # Auto-place kerbs along tight corners
    kerb_zones: list[KerbZone] = []
    curv_thresh = 0.0065
    in_k = False
    k_start = 0
    k_side = "left"
    for i in range(n_samples):
        k = float(curvature[i])
        if abs(k) >= curv_thresh:
            side = "left" if k > 0 else "right"  # inside apex kerb
            if not in_k:
                in_k = True
                k_start = i
                k_side = side
            elif side != k_side:
                if (i - k_start) * actual_ds >= 10.0:
                    kerb_zones.append(KerbZone(s_start=float(s_targets[k_start]), s_end=float(s_targets[i - 1]), side=k_side))
                k_start = i
                k_side = side
        else:
            if in_k:
                if (i - k_start) * actual_ds >= 10.0:
                    kerb_zones.append(KerbZone(s_start=float(s_targets[k_start]), s_end=float(s_targets[i - 1]), side=k_side))
                in_k = False
    if in_k and (n_samples - k_start) * actual_ds >= 10.0:
        kerb_zones.append(KerbZone(s_start=float(s_targets[k_start]), s_end=float(s_targets[-1]), side=k_side))

    # Auto-place anti-cut checkpoints every ~150 m
    n_gates = max(8, int(round(raw_len / 150.0)))
    gate_s = np.linspace(0.0, raw_len, n_gates, endpoint=False)
    checkpoints = [CheckpointGate(idx=idx, s=float(gs)) for idx, gs in enumerate(gate_s)]

    # Identify major braking zones (entry to sharp corners after straighter sections)
    braking_zones: list[float] = []
    last_bz = -200.0
    for i in range(n_samples):
        prev_k = abs(curvature[(i - 25) % n_samples])
        curr_k = abs(curvature[i])
        if curr_k > 0.011 and prev_k < 0.004 and (s_targets[i] - last_bz) > 160.0:
            bz_s = float((s_targets[i] - 90.0) % raw_len)
            braking_zones.append(bz_s)
            last_bz = s_targets[i]

    n_corners = count_corners(curvature, actual_ds)

    return TrackData(
        track_id=meta.track_id,
        name=meta.name,
        difficulty=meta.difficulty,
        length_m=float(raw_len),
        ds_m=float(actual_ds),
        num_corners=int(n_corners),
        is_figure8=meta.is_figure8,
        is_street=meta.is_street,
        s=[float(v) for v in s_targets],
        points=pts.tolist(),
        tangents=tangents.tolist(),
        normals=normals.tolist(),
        binormals=binormals.tolist(),
        curvature=curvature.tolist(),
        vert_curvature=vert_curvature.tolist(),
        grade=grade.tolist(),
        banking=bank.tolist(),
        w_left=w_left.tolist(),
        w_right=w_right.tolist(),
        runoff_left=runoff.tolist(),
        runoff_right=runoff.tolist(),
        runoff_type=runoff_type.tolist(),
        kerb_zones=kerb_zones,
        checkpoints=checkpoints,
        braking_zones=braking_zones,
        description=meta.description,
    )


def _polar_loop(
    n_pts: int,
    radii: np.ndarray,
    elev_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    bank_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    w_half_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    runoff_val: float = 10.0,
    runoff_type_val: int = SURFACE_GRAVEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean non-self-intersecting closed control points from radial modulation."""
    theta = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    x = radii * np.cos(theta)
    y = radii * np.sin(theta)
    z = elev_fn(theta) if elev_fn is not None else np.zeros(n_pts)
    pts = np.column_stack([x, y, z])
    bank = bank_fn(theta) if bank_fn is not None else np.zeros(n_pts)
    w_half = w_half_fn(theta) if w_half_fn is not None else np.full(n_pts, 6.75)
    runoff = np.full(n_pts, runoff_val)
    r_type = np.full(n_pts, runoff_type_val, dtype=int)
    return pts, bank, w_half, w_half.copy(), runoff, r_type


def _build_track_01() -> TrackData:
    # Autodromo Velocita: 4.2 km high-speed ring, 7 corners, flat, 14 m wide
    meta = TRACK_REGISTRY[0]
    raw_xy = np.array([
        [0, -240], [260, -240], [540, -225], [690, -135], [680, 25],
        [520, 120], [340, 110], [210, 185], [40, 240], [-190, 235],
        [-380, 195], [-560, 120], [-640, -20], [-540, -175], [-310, -235],
    ], dtype=np.float64)
    n = len(raw_xy)
    pts = np.column_stack([raw_xy, np.zeros(n)])
    bank = np.zeros(n)
    w = np.full(n, 7.0)
    ro = np.full(n, 12.0)
    rt = np.full(n, SURFACE_GRAVEL, dtype=int)
    return _resample_periodic_track(meta, pts, bank, w, w, ro, rt)


def _build_track_02() -> TrackData:
    # Circuito del Club: 4.5 km, 11 corners, hairpins & double apex, 13.5 m wide
    meta = TRACK_REGISTRY[1]
    raw_xy = np.array([
        [-220, -260], [180, -260], [500, -255], [660, -170], [590, -35],
        [400, -65], [320, 45], [460, 155], [370, 275], [140, 260],
        [10, 150], [-140, 255], [-360, 265], [-520, 165], [-430, 35],
        [-580, -85], [-490, -235],
    ], dtype=np.float64)
    n = len(raw_xy)
    pts = np.column_stack([raw_xy, np.zeros(n)])
    bank = np.zeros(n)
    w = np.full(n, 6.75)
    ro = np.full(n, 10.0)
    rt = np.full(n, SURFACE_GRAVEL, dtype=int)
    return _resample_periodic_track(meta, pts, bank, w, w, ro, rt)


def _build_track_03() -> TrackData:
    # Chicane Park: 4.8 km, 14 corners, rhythmic chicanes & esses
    meta = TRACK_REGISTRY[2]
    raw_xy = np.array([
        [-260, -270], [120, -270], [420, -265], [560, -195], [500, -90],
        [610, 10], [530, 145], [360, 115], [270, 235], [110, 255],
        [-10, 145], [-130, 240], [-290, 210], [-360, 105], [-510, 135],
        [-610, 25], [-530, -110], [-610, -205], [-440, -265],
    ], dtype=np.float64)
    n = len(raw_xy)
    pts = np.column_stack([raw_xy, np.zeros(n)])
    bank = np.zeros(n)
    w = np.full(n, 6.5)
    ro = np.full(n, 10.0)
    rt = np.full(n, SURFACE_GRASS, dtype=int)
    return _resample_periodic_track(meta, pts, bank, w, w, ro, rt)


def _build_track_04() -> TrackData:
    # Grand Prix Sud: 5.3 km, 16 corners, 1.1 km main straight + +/-18 m elevation
    meta = TRACK_REGISTRY[3]
    raw_xyz = np.array([
        [-450, -320, 0.0], [-50, -320, 0.0], [350, -320, 1.0], [720, -315, 2.0],
        [830, -210, 5.0], [700, -100, 9.0], [540, -140, 12.0], [450, -20, 16.0],
        [600, 110, 18.0], [510, 265, 15.0], [290, 285, 10.0], [160, 160, 6.0],
        [10, 275, 2.0], [-210, 290, -4.0], [-340, 165, -9.0], [-480, 255, -14.0],
        [-680, 175, -18.0], [-610, 25, -12.0], [-740, -115, -6.0], [-650, -280, -2.0],
    ], dtype=np.float64)
    n = len(raw_xyz)
    bank = np.zeros(n)
    w = np.full(n, 6.5)
    ro = np.full(n, 11.0)
    rt = np.full(n, SURFACE_GRAVEL, dtype=int)
    return _resample_periodic_track(meta, raw_xyz, bank, w, w, ro, rt)


def _build_track_05() -> TrackData:
    # Silvercrest International: 5.7 km, 18 corners, fast esses & aero kinks
    meta = TRACK_REGISTRY[4]
    raw_xyz = np.array([
        [-380, -350, 0.0], [120, -350, 0.0], [560, -340, 2.0], [760, -230, 4.0],
        [690, -90, 6.0], [530, -120, 5.0], [450, -10, 7.0], [600, 95, 9.0],
        [520, 225, 8.0], [340, 195, 6.0], [220, 310, 4.0], [40, 260, 2.0],
        [-90, 345, 0.0], [-270, 290, -2.0], [-360, 170, -4.0], [-520, 230, -3.0],
        [-660, 120, -1.0], [-560, -20, 1.0], [-700, -150, 2.0], [-610, -310, 1.0],
    ], dtype=np.float64)
    n = len(raw_xyz)
    bank = np.zeros(n)
    w = np.full(n, 6.75)
    ro = np.full(n, 12.0)
    rt = np.full(n, SURFACE_GRASS, dtype=int)
    return _resample_periodic_track(meta, raw_xyz, bank, w, w, ro, rt)


def _build_track_06() -> TrackData:
    # Montagna Circuit: 5.5 km, 15 corners, +/-45 m elevation, blind crests & downhill hairpin
    meta = TRACK_REGISTRY[5]
    raw_xyz = np.array([
        [-320, -330, 0.0], [150, -330, 4.0], [580, -300, 18.0], [720, -160, 34.0],
        [590, -20, 45.0], [420, -60, 38.0], [340, 80, 22.0], [480, 220, 8.0],
        [330, 330, -12.0], [110, 270, -26.0], [-40, 355, -38.0], [-250, 310, -45.0],
        [-390, 180, -34.0], [-560, 210, -20.0], [-660, 60, -8.0], [-520, -70, -2.0],
        [-640, -220, 3.0], [-490, -320, 1.0],
    ], dtype=np.float64)
    n = len(raw_xyz)
    bank = np.array([0, 0, 0.04, 0.08, 0.08, -0.05, 0.04, 0.06, 0.06, -0.04, 0.05, 0.06, 0.04, 0.05, 0.06, -0.04, 0.06, 0.0])
    w = np.full(n, 6.25)
    ro = np.full(n, 9.0)
    rt = np.full(n, SURFACE_GRAVEL, dtype=int)
    return _resample_periodic_track(meta, raw_xyz, bank, w, w, ro, rt)


def _build_track_07() -> TrackData:
    # Ardennes Forest GP: 6.9 km, 19 corners, +/-90 m elevation, uphill compression & fast straights
    meta = TRACK_REGISTRY[6]
    raw_xyz = np.array([
        [-450, -420, -20.0], [80, -420, -32.0], [420, -390, -15.0], [660, -250, 25.0],
        [860, -120, 62.0], [920, 80, 88.0], [740, 220, 90.0], [540, 150, 72.0],
        [430, 290, 54.0], [220, 370, 32.0], [40, 250, 16.0], [-140, 380, -10.0],
        [-380, 410, -36.0], [-560, 290, -58.0], [-470, 130, -72.0], [-660, 20, -88.0],
        [-840, -140, -76.0], [-740, -310, -52.0], [-880, -410, -36.0], [-680, -440, -24.0],
    ], dtype=np.float64)
    n = len(raw_xyz)
    bank = np.zeros(n)
    bank[3:7] = 0.07
    bank[14:18] = 0.06
    w = np.full(n, 6.5)
    ro = np.full(n, 10.0)
    rt = np.full(n, SURFACE_GRAVEL, dtype=int)
    return _resample_periodic_track(meta, raw_xyz, bank, w, w, ro, rt)


def _build_track_08() -> TrackData:
    # Suzukaze Figure-8: 5.8 km, 18 corners, true overpass figure-8 crossover
    # Lower pass crosses (0, 0, z=0) heading northeast (+45 deg);
    # Upper pass crosses (0, 0, z=9.0) heading northwest (+135 deg).
    meta = TRACK_REGISTRY[7]
    raw_xyz = np.array([
        # Start straight bottom-left -> approach lower crossover (0,0,0)
        [-280, -280, 0.0], [-120, -120, 0.0], [0, 0, 0.0], [140, 140, 0.5],
        # East loop: fast esses & hairpin
        [320, 280, 3.0], [520, 250, 6.0], [680, 120, 4.0], [640, -60, 2.0],
        [480, -110, 1.0], [560, -260, 3.0], [410, -370, 5.0], [210, -260, 7.5],
        # Upper overpass crossing (0,0,9.5) heading NW!
        [0, 0, 9.5], [-160, 160, 8.0],
        # West loop: Spoon double-apex & 130R sweeper back to start
        [-340, 310, 5.0], [-560, 340, 2.0], [-700, 190, 0.0], [-610, 30, -1.0],
        [-710, -130, -1.0], [-560, -290, 0.0], [-410, -330, 0.0],
    ], dtype=np.float64)
    n = len(raw_xyz)
    bank = np.zeros(n)
    w = np.full(n, 6.25)
    ro = np.full(n, 9.0)
    rt = np.full(n, SURFACE_GRAVEL, dtype=int)
    return _resample_periodic_track(meta, raw_xyz, bank, w, w, ro, rt)


def _build_track_09() -> TrackData:
    # Port Azur Street GP: 4.1 km, 19 corners, tight walls, 9.5-11 m narrow width
    meta = TRACK_REGISTRY[8]
    raw_xyz = np.array([
        [-240, -230, 0.0], [80, -230, 0.0], [340, -215, 2.0], [460, -130, 6.0],
        [410, -25, 10.0], [510, 55, 14.0], [460, 175, 16.0], [310, 155, 14.0],
        [240, 250, 10.0], [85, 240, 7.0], [10, 130, 4.0], [-120, 225, 2.0],
        [-280, 235, 1.0], [-360, 130, 0.0], [-270, 35, 0.0], [-420, -25, 0.0],
        [-470, -135, 0.0], [-370, -220, 0.0],
    ], dtype=np.float64)
    n = len(raw_xyz)
    bank = np.zeros(n)
    # Narrow 9.5 m - 11.0 m width (half-width 4.75 - 5.5 m)
    w = np.array([5.5, 5.5, 5.2, 4.8, 4.75, 4.75, 5.0, 4.8, 5.0, 5.0, 4.75, 5.0, 5.2, 4.8, 4.75, 5.0, 5.0, 5.3])
    ro = np.full(n, 0.65)  # Tight street walls!
    rt = np.full(n, SURFACE_WALL, dtype=int)
    return _resample_periodic_track(meta, raw_xyz, bank, w, w, ro, rt)


def _build_track_10() -> TrackData:
    # Grune Holle Nord: 20.8 km, 73+ corners, +/-300 m elevation, banked Karussell, 2 km main straight
    meta = TRACK_REGISTRY[9]
    n_pts = 260
    theta = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)

    # Macro-shape: large elongated forest circuit (~3,200 m radius) with zero global self-overlap
    base_r = (
        3100.0
        + 420.0 * np.cos(2.0 * theta - 0.3)
        + 260.0 * np.sin(3.0 * theta + 0.5)
        + 180.0 * np.cos(4.0 * theta)
    )

    # Smooth window around theta in [5.25, 6.10] (~2.1 km Dottinger-Hohe straight)
    # where high-frequency corner oscillations fade out
    straight_mask = np.ones(n_pts, dtype=np.float64)
    for i, th in enumerate(theta):
        # Distance from straight center at th = 5.65
        d = abs((th - 5.65 + math.pi) % (2.0 * math.pi) - math.pi)
        if d < 0.36:
            straight_mask[i] = max(0.0, (d - 0.20) / 0.16) ** 2

    # Multi-harmonic technical corner sequences (73+ distinct turns around the 20.8 km loop)
    corner_wiggle = straight_mask * (
        115.0 * np.sin(23.0 * theta + 0.2)
        + 78.0 * np.cos(39.0 * theta - 0.4)
        + 46.0 * np.sin(53.0 * theta + 1.1)
    )
    radii = base_r + corner_wiggle

    # Elevation: spans ~310 m (-110 m valley to +205 m mountain crest) with rapid crests & compressions
    z = (
        45.0
        + 115.0 * np.sin(theta - 0.5)
        + 48.0 * np.cos(3.0 * theta + 0.8)
        + 26.0 * np.sin(11.0 * theta) * straight_mask
        + 14.0 * np.cos(27.0 * theta) * straight_mask
    )

    x = radii * np.cos(theta)
    y = radii * np.sin(theta)
    pts = np.column_stack([x, y, z])

    # Banked Karussell-style bowl around theta ~ 2.4 rad + subtle camber elsewhere
    bank = 0.04 * np.sin(19.0 * theta) * straight_mask
    karussell_mask = np.exp(-((theta - 2.40) / 0.07) ** 2)
    bank += 0.24 * karussell_mask

    # Narrow Nordschleife width: 9.5 m - 11.5 m (half-width 4.75 - 5.75 m)
    w_half = 5.25 + 0.45 * np.cos(5.0 * theta)
    # Wider on main straight
    w_half = w_half + (1.0 - straight_mask) * 1.25

    runoff = np.full(n_pts, 4.5)  # Close forest Armco barriers
    runoff_type = np.where((np.arange(n_pts) % 5) == 0, SURFACE_GRAVEL, SURFACE_GRASS)

    return _resample_periodic_track(meta, pts, bank, w_half, w_half, runoff, runoff_type)


BUILDERS: dict[str, Callable[[], TrackData]] = {
    "track_01": _build_track_01,
    "track_02": _build_track_02,
    "track_03": _build_track_03,
    "track_04": _build_track_04,
    "track_05": _build_track_05,
    "track_06": _build_track_06,
    "track_07": _build_track_07,
    "track_08": _build_track_08,
    "track_09": _build_track_09,
    "track_10": _build_track_10,
}


def generate_all_track_data(out_dir: str | Path) -> list[Path]:
    """Generate and write all 10 track_XX_data.json files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for meta in TRACK_REGISTRY:
        data = BUILDERS[meta.track_id]()
        ok, min_clear = verify_track_clearance(data)
        if not ok:
            raise ValueError(f"{meta.track_id} failed 3D clearance check (min_clearance={min_clear:.2f} m)")
        path = data.to_json(out / f"{meta.track_id}_data.json")
        written.append(path)
    return written


if __name__ == "__main__":
    paths = generate_all_track_data("assets/tracks")
    for p in paths:
        td = TrackData.from_json(p)
        z_arr = np.asarray(td.points)[:, 2]
        print(
            f"{td.track_id}: {td.name} | len={td.length_m:.0f}m | corners={td.num_corners} | "
            f"elev_span={z_arr.max() - z_arr.min():.1f}m"
        )
