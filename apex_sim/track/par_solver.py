"""Analytical friction-circle optimal lap-time solver for mastery par calibration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from apex_sim.track.spline import TrackSpline

GRAVITY = 9.81
AIR_DENSITY = 1.225


def compute_par_lap_time(
    track: TrackSpline,
    car_spec: dict[str, Any],
    grip_utilization: float = 0.94,
) -> tuple[float, np.ndarray]:
    """Compute realistic competitive par lap time (s) and optimal speed profile (m/s).

    Uses a closed-loop forward-backward quasi-steady-state friction-circle solver
    accounting for aero downforce, drag, longitudinal grade, lateral banking,
    vertical crest/compression load, and engine power limits.
    """
    n = track.n_pts
    ds = track.ds_m

    mass = float(car_spec["mass_kg"])
    power_w = float(car_spec["peak_power_kw"]) * 1000.0 * 0.92  # drivetrain efficiency
    mu0 = float(car_spec["tire_mu0"]) * grip_utilization
    cl_a = float(car_spec["aero_cl_a"])
    cd_a = float(car_spec["aero_cd_a"])

    # Theoretical aero-drag top speed
    v_top = (2.0 * power_w / max(AIR_DENSITY * cd_a, 1e-4)) ** (1.0 / 3.0)

    curv = np.abs(track.curvature_np)
    grade = track.grade_np
    bank = track.banking_np
    vcurv = track.vert_curvature_np
    signed_curv = track.curvature_np

    # 1. Cornering speed limit at each sample
    v_max = np.full(n, v_top, dtype=np.float64)
    for i in range(n):
        k = curv[i]
        if k < 1e-4:
            continue
        # Banking assists lateral acceleration when banking sign matches turn direction
        bank_sign = 1.0 if signed_curv[i] >= 0.0 else -1.0
        g_norm = GRAVITY * math.cos(grade[i]) * math.cos(bank[i])
        bank_lat = GRAVITY * math.sin(bank[i]) * bank_sign

        # v^2 * (k - mu0*(vcurv + 0.5*rho*cl_a/mass)) <= mu0*g_norm + bank_lat
        aero_k = 0.5 * AIR_DENSITY * cl_a / mass
        eff_denom = k - mu0 * (vcurv[i] + aero_k)
        rhs = max(0.5, mu0 * g_norm + bank_lat)
        if eff_denom > 1e-4:
            v_lim = math.sqrt(rhs / eff_denom)
            v_max[i] = min(v_top, max(8.0, v_lim))

    v = v_max.copy()

    def _effective_g(idx: int, spd: float) -> float:
        aero_g = 0.5 * AIR_DENSITY * cl_a * (spd * spd) / mass
        return max(
            1.5,
            GRAVITY * math.cos(grade[idx]) * math.cos(bank[idx])
            + spd * spd * vcurv[idx]
            + aero_g,
        )

    # 2. Two-lap forward pass (acceleration)
    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            vi = v[i]
            g_eff = _effective_g(i, vi)
            drag = 0.5 * AIR_DENSITY * cd_a * vi * vi / mass
            f_eng = power_w / (mass * max(vi, 5.0))
            a_tire = mu0 * g_eff
            # Combine lateral demand from current cornering
            a_lat = vi * vi * curv[i]
            a_long_avail = math.sqrt(max(0.0, a_tire * a_tire - min(a_lat, a_tire) ** 2))
            a_fwd = min(f_eng, a_long_avail) - GRAVITY * math.sin(grade[i]) - drag
            v_next_sq = max(25.0, vi * vi + 2.0 * a_fwd * ds)
            v[j] = min(v[j], math.sqrt(v_next_sq))

    # 3. Two-lap backward pass (braking)
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            vj = v[j]
            g_eff = _effective_g(j, vj)
            drag = 0.5 * AIR_DENSITY * cd_a * vj * vj / mass
            a_tire = mu0 * g_eff
            a_lat = vj * vj * curv[j]
            a_long_avail = math.sqrt(max(0.0, a_tire * a_tire - min(a_lat, a_tire) ** 2))
            a_brk = a_long_avail + GRAVITY * math.sin(grade[j]) + drag
            v_prev_sq = max(25.0, vj * vj + 2.0 * a_brk * ds)
            v[i] = min(v[i], math.sqrt(v_prev_sq))

    v_mid = 0.5 * (v + np.roll(v, -1))
    par_time_s = float(np.sum(ds / np.maximum(v_mid, 5.0)))
    return par_time_s, v.astype(np.float32)
