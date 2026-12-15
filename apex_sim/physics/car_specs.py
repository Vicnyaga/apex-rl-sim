"""Car class specifications (Gr.4, Gr.3, Gr.1) and vehicle dynamics descriptor vector."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CarSpec:
    car_class: str
    display_name: str
    class_idx: int
    mass_kg: float
    peak_power_kw: float
    max_torque_nm: float
    max_rpm: float
    shift_rpm: float
    idle_rpm: float
    drivetrain: str
    front_drive_split: float
    num_gears: int
    gear_ratios: tuple[float, ...]
    final_drive: float
    wheelbase_m: float
    front_track_m: float
    rear_track_m: float
    wheel_radius_m: float
    wheel_width_m: float
    wheel_inertia_kgm2: float
    cg_height_m: float
    front_weight_frac: float
    roll_stiffness_front: float
    tire_mu0: float
    pacejka_b: float
    pacejka_c: float
    pacejka_e: float
    load_sensitivity: float
    aero_cl_a: float
    aero_cd_a: float
    aero_front_frac: float
    max_brake_torque_nm: float
    brake_bias_front: float
    max_steer_rad: float
    steer_rate_rad_s: float
    abs_enabled: bool = False
    tc_enabled: bool = False

    def descriptor_vector(self) -> np.ndarray:
        """Return 8 normalized physical parameters for privileged Critic conditioning."""
        pw = self.peak_power_kw / self.mass_kg
        max_brk_g = (self.max_brake_torque_nm / (self.mass_kg * self.wheel_radius_m * 9.81)) / 4.5
        return np.array(
            [
                self.mass_kg / 1500.0,
                pw,
                self.tire_mu0 / 2.2,
                self.aero_cl_a / 7.0,
                self.wheelbase_m / 3.2,
                self.brake_bias_front,
                self.front_drive_split,
                max_brk_g,
            ],
            dtype=np.float32,
        )

    def to_solver_dict(self) -> dict[str, float]:
        return {
            "mass_kg": self.mass_kg,
            "peak_power_kw": self.peak_power_kw,
            "tire_mu0": self.tire_mu0,
            "aero_cl_a": self.aero_cl_a,
            "aero_cd_a": self.aero_cd_a,
        }


def load_car_specs(path: str | Path = "assets/cars/car_specs.json") -> dict[str, CarSpec]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, CarSpec] = {}
    for key, val in raw.items():
        item = dict(val)
        item["gear_ratios"] = tuple(float(g) for g in item["gear_ratios"])
        out[key] = CarSpec(**item)
    return out
