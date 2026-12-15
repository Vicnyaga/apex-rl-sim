"""Tests validating Blender-exported .glb tracks, rigged car meshes, and car_specs.json."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read_glb_json(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    assert raw[:4] == b"glTF", f"{glb_path} missing glTF magic header"
    chunk_len, chunk_type = struct.unpack("<II", raw[12:20])
    assert chunk_type == 0x4E4F534A, "Expected JSON chunk first in GLB"
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


def test_car_specs_valid_and_ordered() -> None:
    specs_path = ROOT / "assets/cars/car_specs.json"
    assert specs_path.exists()
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    assert set(specs.keys()) == {"gr4", "gr3", "gr1"}
    assert specs["gr4"]["tire_mu0"] < specs["gr3"]["tire_mu0"] < specs["gr1"]["tire_mu0"]
    assert specs["gr4"]["aero_cl_a"] < specs["gr3"]["aero_cl_a"] < specs["gr1"]["aero_cl_a"]
    pw4 = specs["gr4"]["peak_power_kw"] / specs["gr4"]["mass_kg"]
    pw3 = specs["gr3"]["peak_power_kw"] / specs["gr3"]["mass_kg"]
    pw1 = specs["gr1"]["peak_power_kw"] / specs["gr1"]["mass_kg"]
    assert pw4 < pw3 < pw1


@pytest.mark.parametrize("car_class", ["gr4", "gr3", "gr1"])
def test_car_glb_exists_within_budget_and_rigged(car_class: str) -> None:
    glb = ROOT / f"assets/cars/{car_class}.glb"
    assert glb.exists(), f"Missing Blender car asset: {glb}"
    size_mb = glb.stat().st_size / (1024 * 1024)
    assert 0.005 < size_mb < 2.0, f"{car_class}.glb size {size_mb:.2f} MB out of budget"
    gltf = _read_glb_json(glb)
    node_names = {n.get("name", "") for n in gltf.get("nodes", [])}
    for wheel in ("Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"):
        assert wheel in node_names, f"{car_class}.glb missing rigged node {wheel}"


@pytest.mark.parametrize("idx", range(1, 11))
def test_track_glb_exists_and_within_budget(idx: int) -> None:
    glb = ROOT / f"assets/tracks/track_{idx:02d}.glb"
    data_json = ROOT / f"assets/tracks/track_{idx:02d}_data.json"
    assert data_json.exists(), f"Missing track json: {data_json}"
    assert glb.exists(), f"Missing Blender track asset: {glb}"
    size_mb = glb.stat().st_size / (1024 * 1024)
    max_mb = 15.0 if idx == 10 else 5.0
    assert 0.01 < size_mb < max_mb, f"track_{idx:02d}.glb size {size_mb:.2f} MB exceeds {max_mb} MB"
    gltf = _read_glb_json(glb)
    assert len(gltf.get("meshes", [])) >= 3
