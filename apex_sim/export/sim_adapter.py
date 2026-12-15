"""SimAdapter interface for deploying trained ONNX policies to external sims & real cars."""

from __future__ import annotations

import json
import math
import socket
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from apex_sim.env.telemetry import ACTOR_OBS_DIM, FRAME_STACK, FrameStacker


class SimAdapter(ABC):
    """Abstract adapter translating external sim / CAN+IMU+GPS telemetry into policy controls."""

    def __init__(self, policy_onnx_path: str | Path) -> None:
        self.policy_path = Path(policy_onnx_path)
        self.session = ort.InferenceSession(str(self.policy_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.stacker = FrameStacker(ACTOR_OBS_DIM, FRAME_STACK)
        self._initialized = False

    def reset_history(self) -> None:
        self._initialized = False

    @abstractmethod
    def read_raw_telemetry(self) -> dict[str, Any]:
        """Read one telemetry packet from the external simulator or vehicle bus."""

    @abstractmethod
    def send_controls(self, steer: float, throttle: float, brake: float) -> None:
        """Send normalized [steer (-1..1), throttle (0..1), brake (0..1)] commands."""

    def build_actor_obs(self, raw: dict[str, Any]) -> np.ndarray:
        """Map standardized external telemetry dict into 74-dim transferable observation."""
        w_left = float(raw.get("w_left", 6.5))
        w_right = float(raw.get("w_right", 6.5))
        half_w = max(0.5 * (w_left + w_right), 1.0)
        lat_off = float(raw.get("lat_offset", 0.0))
        heading_err = float(raw.get("heading_err", 0.0))
        wheel_spds = np.asarray(raw.get("wheel_speeds_ms", [0.0, 0.0, 0.0, 0.0]), dtype=np.float32) / 100.0

        lidar = np.clip(np.asarray(raw.get("lidar", np.full(11, 50.0)), dtype=np.float32) / 120.0, 0.0, 1.0)
        la = np.asarray(raw.get("lookahead", np.zeros((10, 4))), dtype=np.float32)
        la_scaled = np.column_stack(
            [
                np.clip(la[:, 0] * 50.0, -2.0, 2.0),
                np.clip(la[:, 1] / 0.4, -1.5, 1.5),
                np.clip(la[:, 2] / 0.35, -1.5, 1.5),
                np.clip(la[:, 3] / 20.0, 0.0, 2.0),
            ]
        ).reshape(-1)

        base = np.array(
            [
                float(raw.get("vx", 0.0)) / 100.0,
                float(raw.get("vy", 0.0)) / 30.0,
                float(raw.get("vz", 0.0)) / 15.0,
                float(raw.get("ax_g", 0.0)) / 5.0,
                float(raw.get("ay_g", 0.0)) / 5.0,
                float(raw.get("az_g", 1.0)) / 5.0,
                float(raw.get("yaw_rate", 0.0)) / 3.0,
                float(raw.get("pitch_rate", 0.0)) / 2.0,
                float(raw.get("roll_rate", 0.0)) / 2.0,
                float(raw.get("steer_cmd", 0.0)),
                float(raw.get("throttle", 0.0)),
                float(raw.get("brake", 0.0)),
                float(raw.get("rpm_norm", 0.2)),
                float(raw.get("gear_norm", 0.16)),
                float(wheel_spds[0]),
                float(wheel_spds[1]),
                float(wheel_spds[2]),
                float(wheel_spds[3]),
                float(np.clip(lat_off / half_w, -3.0, 3.0)),
                float(np.clip((w_left - lat_off) / 15.0, -2.0, 2.0)),
                float(np.clip((w_right + lat_off) / 15.0, -2.0, 2.0)),
                math.sin(heading_err),
                math.cos(heading_err),
            ],
            dtype=np.float32,
        )
        return np.concatenate([base, lidar, la_scaled.astype(np.float32)])

    def step_policy(self, raw: dict[str, Any] | None = None) -> tuple[float, float, float]:
        """Run 1 inference step from raw telemetry (or read_raw_telemetry) and return controls."""
        packet = self.read_raw_telemetry() if raw is None else raw
        obs_1 = self.build_actor_obs(packet)
        if not self._initialized:
            stacked = self.stacker.reset(obs_1)
            self._initialized = True
        else:
            stacked = self.stacker.push(obs_1)

        out = self.session.run(None, {self.input_name: stacked[None, :]})[0][0]
        steer = float(np.clip(out[0], -1.0, 1.0))
        throttle = float(np.clip(out[1], 0.0, 1.0))
        brake = float(np.clip(out[2], 0.0, 1.0))
        if raw is None:
            self.send_controls(steer, throttle, brake)
        return steer, throttle, brake


class MockExternalSimAdapter(SimAdapter):
    """Reference adapter for testing external sim deployment without a live game process."""

    def __init__(self, policy_onnx_path: str | Path) -> None:
        super().__init__(policy_onnx_path)
        self.sent_commands: list[tuple[float, float, float]] = []

    def read_raw_telemetry(self) -> dict[str, Any]:
        return {
            "vx": 35.0,
            "vy": 0.2,
            "vz": 0.0,
            "ax_g": 0.1,
            "ay_g": 0.4,
            "az_g": 1.0,
            "yaw_rate": 0.05,
            "pitch_rate": 0.0,
            "roll_rate": 0.0,
            "steer_cmd": 0.05,
            "throttle": 0.8,
            "brake": 0.0,
            "rpm_norm": 0.72,
            "gear_norm": 0.50,
            "wheel_speeds_ms": [35.0, 35.0, 35.2, 35.2],
            "lat_offset": 0.3,
            "w_left": 6.5,
            "w_right": 6.5,
            "heading_err": 0.02,
            "lidar": np.full(11, 25.0, dtype=np.float32),
            "lookahead": np.zeros((10, 4), dtype=np.float32),
        }

    def send_controls(self, steer: float, throttle: float, brake: float) -> None:
        self.sent_commands.append((steer, throttle, brake))


class UDPSimAdapterStub(SimAdapter):
    """UDP JSON bridge template for Assetto Corsa / CARLA / BeamNG / ROS2 vehicle stacks."""

    def __init__(
        self,
        policy_onnx_path: str | Path,
        listen_port: int = 9998,
        target_host: str = "127.0.0.1",
        target_port: int = 9999,
    ) -> None:
        super().__init__(policy_onnx_path)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", listen_port))
        self.sock.settimeout(0.1)
        self.target = (target_host, target_port)

    def read_raw_telemetry(self) -> dict[str, Any]:
        data, _ = self.sock.recvfrom(65535)
        return json.loads(data.decode("utf-8"))

    def send_controls(self, steer: float, throttle: float, brake: float) -> None:
        payload = json.dumps({"steer": steer, "throttle": throttle, "brake": brake}).encode("utf-8")
        self.sock.sendto(payload, self.target)
