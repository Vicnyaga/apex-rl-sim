"""Shared combined-slip Pacejka Magic Formula tire model (NumPy & PyTorch).

Sign convention (right-handed wheel frame: +X forward, +Y left):
- kappa > 0 (wheel spinning faster than ground) -> F_wx > 0 (forward traction).
- alpha = atan2(-v_wy, max(|v_wx|, v_eps)): positive when steering left (+delta),
  producing positive F_wy > 0 (lateral force pushing car left, +Y).
"""

from __future__ import annotations

import numpy as np
import torch

SURFACE_GRIP_MAP = (1.00, 0.85, 0.55, 0.40, 0.35)  # asphalt, kerb, grass, gravel, wall
SURFACE_DRAG_MAP = (0.015, 0.025, 0.085, 0.220, 0.350)  # rolling drag coeff

PEAK_KAPPA = 0.12
PEAK_ALPHA = 0.14
V_EPS_SLIP = 1.0


def combined_slip_forces_np(
    kappa: np.ndarray,
    alpha: np.ndarray,
    fz: np.ndarray,
    mu0: float,
    pacejka_b: float,
    pacejka_c: float,
    pacejka_e: float,
    load_sens: float,
    fz0: float,
    surface_grip: np.ndarray,
    thermal_grip: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (F_wx, F_wy, friction_util) for 4 wheels in NumPy."""
    load_factor = np.clip(1.0 - load_sens * (fz - fz0) / max(fz0, 1.0), 0.65, 1.18)
    mu_eff = mu0 * surface_grip * thermal_grip * load_factor
    d_peak = np.maximum(fz, 1.0) * mu_eff

    sx = kappa / PEAK_KAPPA
    sy = alpha / PEAK_ALPHA
    s_comb = np.sqrt(sx * sx + sy * sy + 1e-8)

    b_norm = pacejka_b * 0.13
    bx = b_norm * s_comb
    f_comb = d_peak * np.sin(pacejka_c * np.arctan(bx - pacejka_e * (bx - np.arctan(bx))))

    f_wx = f_comb * (sx / s_comb)
    f_wy = f_comb * (sy / s_comb)
    util = np.clip(np.sqrt(f_wx * f_wx + f_wy * f_wy) / np.maximum(d_peak, 1.0), 0.0, 1.2)
    return f_wx, f_wy, util


def combined_slip_forces_torch(
    kappa: torch.Tensor,
    alpha: torch.Tensor,
    fz: torch.Tensor,
    mu0: torch.Tensor,
    pacejka_b: torch.Tensor,
    pacejka_c: torch.Tensor,
    pacejka_e: torch.Tensor,
    load_sens: torch.Tensor,
    fz0: torch.Tensor,
    surface_grip: torch.Tensor,
    thermal_grip: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (F_wx, F_wy, friction_util) batched in PyTorch with shape (B, 4)."""
    load_factor = torch.clamp(1.0 - load_sens * (fz - fz0) / torch.clamp(fz0, min=1.0), 0.65, 1.18)
    mu_eff = mu0 * surface_grip * thermal_grip * load_factor
    d_peak = torch.clamp(fz, min=1.0) * mu_eff

    sx = kappa / PEAK_KAPPA
    sy = alpha / PEAK_ALPHA
    s_comb = torch.sqrt(sx * sx + sy * sy + 1e-8)

    b_norm = pacejka_b * 0.13
    bx = b_norm * s_comb
    f_comb = d_peak * torch.sin(pacejka_c * torch.atan(bx - pacejka_e * (bx - torch.atan(bx))))

    f_wx = f_comb * (sx / s_comb)
    f_wy = f_comb * (sy / s_comb)
    util = torch.clamp(torch.sqrt(f_wx * f_wx + f_wy * f_wy) / torch.clamp(d_peak, min=1.0), 0.0, 1.2)
    return f_wx, f_wy, util
