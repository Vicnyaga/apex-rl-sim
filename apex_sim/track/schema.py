"""Data schemas for ApexRLSim FIA Grade 1 tracks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SURFACE_ASPHALT = 0
SURFACE_KERB = 1
SURFACE_GRASS = 2
SURFACE_GRAVEL = 3
SURFACE_WALL = 4


@dataclass
class KerbZone:
    """Represents a raised/painted FIA kerb along one side of the circuit."""

    s_start: float
    s_end: float
    side: str  # "left" or "right"
    width: float = 1.2
    height: float = 0.04
    grip_mult: float = 0.85


@dataclass
class CheckpointGate:
    """Anti-corner-cutting checkpoint gate along the centerline."""

    idx: int
    s: float
    max_shortcut_ratio: float = 0.90


@dataclass
class TrackData:
    """Complete mathematical definition of a closed 3D racing circuit."""

    track_id: str
    name: str
    difficulty: int
    length_m: float
    ds_m: float
    num_corners: int
    is_figure8: bool
    is_street: bool
    s: list[float]
    points: list[list[float]]  # (N, 3) [x, y, z]
    tangents: list[list[float]]  # (N, 3) unit forward tangent
    normals: list[list[float]]  # (N, 3) unit leftward normal in road plane
    binormals: list[list[float]]  # (N, 3) unit upward normal to road surface
    curvature: list[float]  # (N,) signed horizontal curvature (rad/m, + = left)
    vert_curvature: list[float]  # (N,) d^2z/ds^2 (+ = compression, - = crest)
    grade: list[float]  # (N,) longitudinal slope angle theta (rad)
    banking: list[float]  # (N,) lateral banking angle phi (rad, + = left higher)
    w_left: list[float]  # (N,) half-width left to white line (m)
    w_right: list[float]  # (N,) half-width right to white line (m)
    runoff_left: list[float]  # (N,) distance beyond left white line to barrier (m)
    runoff_right: list[float]  # (N,) distance beyond right white line to barrier (m)
    runoff_type: list[int]  # (N,) SURFACE_GRASS / SURFACE_GRAVEL / SURFACE_WALL
    kerb_zones: list[KerbZone] = field(default_factory=list)
    checkpoints: list[CheckpointGate] = field(default_factory=list)
    braking_zones: list[float] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackData:
        kerbs = [KerbZone(**k) for k in data.get("kerb_zones", [])]
        gates = [CheckpointGate(**g) for g in data.get("checkpoints", [])]
        payload = dict(data)
        payload["kerb_zones"] = kerbs
        payload["checkpoints"] = gates
        return cls(**payload)

    @classmethod
    def from_json(cls, path: str | Path) -> TrackData:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
