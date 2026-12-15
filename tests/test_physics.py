"""Physics verification tests: class ordering, trailbraking, oversteer/understeer, fuzzing, and CPU-Torch parity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from apex_sim.physics.car_specs import load_car_specs
from apex_sim.physics.vehicle_cpu import VehicleCPU
from apex_sim.physics.vehicle_torch import VehicleBatchTorch

ROOT = Path(__file__).resolve().parents[1]
FLAT_TRACK = {"grade": 0.0, "banking": 0.0, "vert_curvature": 0.0, "heading_err": 0.0, "z_surface": 0.0, "wheel_surfaces": [0, 0, 0, 0]}


@pytest.fixture(scope="module")
def specs():
    return load_car_specs(ROOT / "assets/cars/car_specs.json")


def test_class_performance_ordering_and_braking(specs) -> None:
    speeds = {}
    for cls in ("gr4", "gr3", "gr1"):
        car = VehicleCPU(specs[cls])
        for _ in range(2000):  # 10 seconds @ 200 Hz
            st = car.step(0.0, 1.0, 0.0, FLAT_TRACK)
        speeds[cls] = st["speed_ms"]
    assert speeds["gr4"] < speeds["gr3"] < speeds["gr1"]
    assert speeds["gr1"] > 80.0  # > 288 km/h in 10s


def test_weight_transfer_and_trailbraking_front_load(specs) -> None:
    car_coast = VehicleCPU(specs["gr3"])
    car_trail = VehicleCPU(specs["gr3"])
    car_coast.reset(0.0, 0.0, 0.0, 0.0, speed=42.0)
    car_trail.reset(0.0, 0.0, 0.0, 0.0, speed=42.0)

    for _ in range(40):
        st_c = car_coast.step(0.25, 0.0, 0.0, FLAT_TRACK)
        st_t = car_trail.step(0.25, 0.0, 0.35, FLAT_TRACK)

    fz_front_coast = float(st_c["fz"][0] + st_c["fz"][1])
    fz_front_trail = float(st_t["fz"][0] + st_t["fz"][1])
    assert fz_front_trail > fz_front_coast + 800.0
    # Trailbraking loads front tires and tightens path curvature (yaw_rate / speed) into the apex
    curv_coast = st_c["yaw_rate"] / st_c["speed_ms"]
    curv_trail = st_t["yaw_rate"] / st_t["speed_ms"]
    assert curv_trail > curv_coast


def test_oversteer_and_understeer_emergence(specs) -> None:
    # Oversteer: heavy throttle in low-gear corner in RWD Gr.3 breaks rear traction
    car_os = VehicleCPU(specs["gr3"])
    car_os.reset(0.0, 0.0, 0.0, 0.0, speed=16.0)
    for _ in range(60):
        st_os = car_os.step(0.20, 1.0, 0.0, FLAT_TRACK)
    rear_slip = float(0.5 * (abs(st_os["alpha"][2]) + abs(st_os["alpha"][3])))
    front_slip = float(0.5 * (abs(st_os["alpha"][0]) + abs(st_os["alpha"][1])))
    assert rear_slip > front_slip

    # Understeer: excessive steering input at very high speed in Gr.4
    car_us = VehicleCPU(specs["gr4"])
    car_us.reset(0.0, 0.0, 0.0, 0.0, speed=60.0)
    for _ in range(40):
        st_us = car_us.step(1.0, 0.0, 0.0, FLAT_TRACK)
    front_slip_us = float(0.5 * (abs(st_us["alpha"][0]) + abs(st_us["alpha"][1])))
    rear_slip_us = float(0.5 * (abs(st_us["alpha"][2]) + abs(st_us["alpha"][3])))
    assert front_slip_us > rear_slip_us


def test_zero_speed_lockup_and_1000_step_fuzz_no_nan(specs) -> None:
    rng = np.random.default_rng(42)
    car = VehicleCPU(specs["gr3"])
    # 0 km/h launch + full brake lockup to stop
    for _ in range(100):
        st = car.step(0.0, 0.0, 1.0, FLAT_TRACK)
        assert math.isfinite(st["speed_ms"]) and np.all(np.isfinite(st["fz"]))
    for _ in range(200):
        st = car.step(0.1, 1.0, 0.0, FLAT_TRACK)
    for _ in range(300):
        st = car.step(0.0, 0.0, 1.0, FLAT_TRACK)
        assert math.isfinite(st["speed_ms"]) and np.all(np.isfinite(st["kappa"]))
    # 1000-step random fuzz
    for _ in range(1000):
        st = car.step(float(rng.uniform(-1, 1)), float(rng.uniform(0, 1)), float(rng.uniform(0, 1)), FLAT_TRACK)
        assert math.isfinite(st["x"]) and math.isfinite(st["y"]) and math.isfinite(st["yaw"])
        assert np.all(np.isfinite(st["fz"])) and np.all(np.isfinite(st["util"]))


def test_cpu_vs_torch_batch_parity(specs) -> None:
    cpu = VehicleCPU(specs["gr3"])
    bat = VehicleBatchTorch([specs["gr3"], specs["gr1"]], device="cpu")

    cpu.reset(10.0, -5.0, 0.0, 0.25, speed=25.0)
    bat.reset_envs(
        torch.tensor([0, 1]),
        torch.tensor([10.0, 0.0]),
        torch.tensor([-5.0, 0.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.25, 0.0]),
        speed=torch.tensor([25.0, 25.0]),
    )

    zeros = torch.zeros(2)
    ws = torch.zeros((2, 4), dtype=torch.long)
    for k in range(200):
        steer = 0.25 * math.sin(k * 0.05)
        thr = 0.8 if k < 120 else 0.0
        brk = 0.0 if k < 120 else 0.55
        st_c = cpu.step(steer, thr, brk, FLAT_TRACK)
        bat.step(
            torch.tensor([steer, steer]),
            torch.tensor([thr, thr]),
            torch.tensor([brk, brk]),
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            ws,
        )

    assert abs(float(bat.x[0]) - st_c["x"]) < 1e-2
    assert abs(float(bat.y[0]) - st_c["y"]) < 1e-2
    assert abs(float(bat.vx[0]) - st_c["vx"]) < 1e-2
    assert abs(float(bat.yaw[0]) - st_c["yaw"]) < 1e-2
