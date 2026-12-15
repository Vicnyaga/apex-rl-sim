"""Blender bpy generator for the 3 rigged race car classes: Gr.4, Gr.3, Gr.1.

Coordinates: Right-handed Z-up, nose along +X, left along +Y, up along +Z,
tire contact patch at Z = 0. Wheels are separate child objects:
Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import bpy
import bmesh
from mathutils import Matrix, Vector


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.collections):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def _make_material(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float = 0.2,
    roughness: float = 0.35,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_color is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _add_box_part(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat_idx: int,
    taper_top_x: float = 1.0,
    taper_top_y: float = 1.0,
    pitch_rad: float = 0.0,
) -> None:
    """Add a tapered/angled box into an existing bmesh."""
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    local_verts = [
        Vector((-hx, -hy, -hz)),
        Vector((hx, -hy, -hz)),
        Vector((hx, hy, -hz)),
        Vector((-hx, hy, -hz)),
        Vector((-hx * taper_top_x, -hy * taper_top_y, hz)),
        Vector((hx * taper_top_x, -hy * taper_top_y, hz)),
        Vector((hx * taper_top_x, hy * taper_top_y, hz)),
        Vector((-hx * taper_top_x, hy * taper_top_y, hz)),
    ]
    rot = Matrix.Rotation(pitch_rad, 3, "Y")
    offset = Vector(center)
    v = [bm.verts.new(offset + (rot @ p)) for p in local_verts]
    faces = [
        (0, 3, 2, 1),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),  # right (-Y)
        (1, 2, 6, 5),  # front (+X)
        (2, 3, 7, 6),  # left (+Y)
        (3, 0, 4, 7),  # back (-X)
    ]
    for f_idx in faces:
        f = bm.faces.new([v[i] for i in f_idx])
        f.material_index = mat_idx


def _create_wheel_object(
    name: str,
    location: tuple[float, float, float],
    radius: float,
    width: float,
    parent: bpy.types.Object,
    tire_mat: bpy.types.Material,
    rim_mat: bpy.types.Material,
) -> bpy.types.Object:
    """Create a wheel mesh centered at origin with rotation axis along local Y."""
    bm = bmesh.new()
    # Tire cylinder rotated so axis is Y
    rot_x = Matrix.Rotation(math.pi * 0.5, 4, "X")
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=radius,
        radius2=radius,
        depth=width,
        matrix=rot_x,
    )
    for f in bm.faces:
        f.material_index = 0

    # Inner alloy rim cylinder
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=16,
        radius1=radius * 0.64,
        radius2=radius * 0.64,
        depth=width * 1.03,
        matrix=rot_x,
    )
    for f in bm.faces:
        if abs(f.calc_center_median().x) < radius * 0.55 and abs(f.calc_center_median().z) < radius * 0.55:
            # Rim faces vs tire faces separated cleanly below by vertex radius
            pass

    # Assign rim material to inner rim faces
    for f in bm.faces:
        c = f.calc_center_median()
        r_xz = math.hypot(c.x, c.z)
        if r_xz < radius * 0.65:
            f.material_index = 1

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(tire_mat)
    obj.data.materials.append(rim_mat)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.location = location
    return obj


def build_car_class(car_class: str, spec: dict[str, Any], out_path: Path) -> Path:
    """Build and export a rigged .glb car model for gr4, gr3, or gr1."""
    _clear_scene()

    wb = float(spec["wheelbase_m"])
    ft = float(spec["front_track_m"])
    rt = float(spec["rear_track_m"])
    wr = float(spec["wheel_radius_m"])
    ww = float(spec["wheel_width_m"])

    # Class liveries & proportions
    palette = {
        "gr4": ((0.06, 0.28, 0.72, 1.0), (0.95, 0.65, 0.08, 1.0)),  # Cobalt Blue + Amber accent
        "gr3": ((0.76, 0.07, 0.09, 1.0), (0.92, 0.92, 0.94, 1.0)),  # Corsa Red + White accent
        "gr1": ((0.90, 0.93, 0.95, 1.0), (0.04, 0.62, 0.36, 1.0)),  # Prototype White + Emerald accent
    }
    primary, accent = palette[car_class]

    mat_body = _make_material(f"{car_class}_Body", primary, metallic=0.55, roughness=0.22)
    mat_accent = _make_material(f"{car_class}_Accent", accent, metallic=0.35, roughness=0.28)
    mat_carbon = _make_material(f"{car_class}_Carbon", (0.05, 0.05, 0.06, 1.0), metallic=0.15, roughness=0.45)
    mat_glass = _make_material(f"{car_class}_Glass", (0.03, 0.05, 0.08, 1.0), metallic=0.85, roughness=0.08)
    mat_head = _make_material(f"{car_class}_Headlight", (1.0, 0.98, 0.88, 1.0), metallic=0.0, roughness=0.1, emission_color=(1.0, 0.98, 0.85, 1.0), emission_strength=3.0)
    mat_tail = _make_material(f"{car_class}_Taillight", (0.95, 0.04, 0.04, 1.0), metallic=0.0, roughness=0.15, emission_color=(1.0, 0.05, 0.03, 1.0), emission_strength=3.5)
    mat_tire = _make_material(f"{car_class}_Tire", (0.04, 0.04, 0.045, 1.0), metallic=0.0, roughness=0.82)
    mat_rim = _make_material(f"{car_class}_Rim", (0.68, 0.70, 0.74, 1.0), metallic=0.88, roughness=0.25)

    bm = bmesh.new()

    if car_class == "gr4":
        body_w = rt * 0.98
        # Lower chassis tub
        _add_box_part(bm, (0.0, 0.0, 0.36), (4.35, body_w, 0.44), 0, taper_top_x=0.95, taper_top_y=0.94)
        # Sloped front nose
        _add_box_part(bm, (1.45, 0.0, 0.40), (1.35, body_w * 0.93, 0.34), 0, taper_top_x=0.85, taper_top_y=0.88, pitch_rad=0.12)
        # Greenhouse cabin
        _add_box_part(bm, (-0.18, 0.0, 0.83), (2.15, body_w * 0.78, 0.46), 3, taper_top_x=0.68, taper_top_y=0.78)
        # Roof cap
        _add_box_part(bm, (-0.22, 0.0, 1.06), (1.35, body_w * 0.62, 0.06), 1)
        # Front lip & rear deck spoiler
        _add_box_part(bm, (2.15, 0.0, 0.14), (0.28, body_w * 0.96, 0.05), 2)
        _add_box_part(bm, (-2.05, 0.0, 0.74), (0.26, body_w * 0.88, 0.04), 2, pitch_rad=-0.16)
        _add_box_part(bm, (-2.02, -0.45, 0.65), (0.14, 0.04, 0.16), 2)
        _add_box_part(bm, (-2.02, 0.45, 0.65), (0.14, 0.04, 0.16), 2)
        # Lights
        _add_box_part(bm, (2.12, 0.56, 0.42), (0.10, 0.28, 0.10), 4)
        _add_box_part(bm, (2.12, -0.56, 0.42), (0.10, 0.28, 0.10), 4)
        _add_box_part(bm, (-2.18, 0.56, 0.52), (0.06, 0.34, 0.09), 5)
        _add_box_part(bm, (-2.18, -0.56, 0.52), (0.06, 0.34, 0.09), 5)

    elif car_class == "gr3":
        body_w = rt * 1.04
        # Widebody GT3 tub & flared fenders
        _add_box_part(bm, (0.0, 0.0, 0.34), (4.55, body_w, 0.42), 0, taper_top_x=0.95, taper_top_y=0.92)
        _add_box_part(bm, (1.35, 0.0, 0.38), (1.55, body_w * 0.96, 0.32), 0, taper_top_x=0.84, taper_top_y=0.86, pitch_rad=0.14)
        # Accent racing stripe
        _add_box_part(bm, (0.20, 0.0, 0.57), (3.40, 0.46, 0.03), 1)
        # Cabin
        _add_box_part(bm, (-0.15, 0.0, 0.78), (2.10, body_w * 0.74, 0.44), 3, taper_top_x=0.65, taper_top_y=0.76)
        _add_box_part(bm, (-0.20, 0.0, 1.00), (1.28, body_w * 0.58, 0.05), 0)
        # Aggressive carbon splitter, side skirts & rear diffuser
        _add_box_part(bm, (2.28, 0.0, 0.10), (0.45, body_w * 1.02, 0.04), 2)
        _add_box_part(bm, (0.0, 0.0, 0.11), (3.00, body_w * 1.04, 0.05), 2)
        _add_box_part(bm, (-2.22, 0.0, 0.18), (0.34, body_w * 0.90, 0.16), 2)
        # Swan-neck GT3 wing
        _add_box_part(bm, (-2.18, 0.0, 0.96), (0.36, body_w * 1.02, 0.05), 2, pitch_rad=-0.20)
        _add_box_part(bm, (-2.15, -0.46, 0.72), (0.18, 0.04, 0.48), 2)
        _add_box_part(bm, (-2.15, 0.46, 0.72), (0.18, 0.04, 0.48), 2)
        _add_box_part(bm, (-2.18, body_w * 0.51, 0.96), (0.42, 0.03, 0.24), 1)
        _add_box_part(bm, (-2.18, -body_w * 0.51, 0.96), (0.42, 0.03, 0.24), 1)
        # Lights
        _add_box_part(bm, (2.25, 0.62, 0.36), (0.10, 0.28, 0.10), 4)
        _add_box_part(bm, (2.25, -0.62, 0.36), (0.10, 0.28, 0.10), 4)
        _add_box_part(bm, (-2.28, 0.0, 0.48), (0.06, body_w * 0.78, 0.07), 5)

    else:  # gr1 LMP / Hypercar
        body_w = rt * 1.06
        # Low-slung monocoque + sculpted sidepods
        _add_box_part(bm, (0.0, 0.0, 0.26), (4.70, body_w * 0.52, 0.34), 0, taper_top_x=0.88, taper_top_y=0.82)
        _add_box_part(bm, (0.05, 0.68, 0.32), (4.45, 0.56, 0.38), 0, taper_top_x=0.90, taper_top_y=0.75)
        _add_box_part(bm, (0.05, -0.68, 0.32), (4.45, 0.56, 0.38), 0, taper_top_x=0.90, taper_top_y=0.75)
        # Teardrop cockpit bubble + dorsal shark fin
        _add_box_part(bm, (0.05, 0.0, 0.62), (1.95, 0.86, 0.38), 3, taper_top_x=0.62, taper_top_y=0.68)
        _add_box_part(bm, (-1.15, 0.0, 0.68), (1.70, 0.05, 0.42), 1)  # Shark fin
        # Underfloor splitter & aero diffuser
        _add_box_part(bm, (2.36, 0.0, 0.08), (0.48, body_w * 1.02, 0.04), 2)
        _add_box_part(bm, (0.0, 0.0, 0.08), (4.40, body_w * 1.02, 0.04), 2)
        # Full-width LMP rear wing
        _add_box_part(bm, (-2.25, 0.0, 0.88), (0.44, body_w * 1.04, 0.05), 2, pitch_rad=-0.22)
        _add_box_part(bm, (-2.22, 0.42, 0.62), (0.24, 0.04, 0.52), 2)
        _add_box_part(bm, (-2.22, -0.42, 0.62), (0.24, 0.04, 0.52), 2)
        _add_box_part(bm, (-2.25, body_w * 0.52, 0.84), (0.52, 0.03, 0.32), 1)
        _add_box_part(bm, (-2.25, -body_w * 0.52, 0.84), (0.52, 0.03, 0.32), 1)
        # Lights
        _add_box_part(bm, (2.28, 0.66, 0.34), (0.08, 0.24, 0.12), 4)
        _add_box_part(bm, (2.28, -0.66, 0.34), (0.08, 0.24, 0.12), 4)
        _add_box_part(bm, (-2.35, 0.68, 0.38), (0.05, 0.28, 0.08), 5)
        _add_box_part(bm, (-2.35, -0.68, 0.38), (0.05, 0.28, 0.08), 5)

    car_mesh = bpy.data.meshes.new(f"{car_class}_Chassis_Mesh")
    bm.to_mesh(car_mesh)
    bm.free()

    car_obj = bpy.data.objects.new(f"{car_class}_Root", car_mesh)
    for m in (mat_body, mat_accent, mat_carbon, mat_glass, mat_head, mat_tail):
        car_obj.data.materials.append(m)
    bpy.context.collection.objects.link(car_obj)

    # Exact axle/track coordinates matching car_specs.json
    half_wb = wb * 0.5
    wheel_positions = {
        "Wheel_FL": (half_wb, ft * 0.5, wr),
        "Wheel_FR": (half_wb, -ft * 0.5, wr),
        "Wheel_RL": (-half_wb, rt * 0.5, wr),
        "Wheel_RR": (-half_wb, -rt * 0.5, wr),
    }
    for w_name, w_loc in wheel_positions.items():
        _create_wheel_object(w_name, w_loc, wr, ww, car_obj, mat_tire, mat_rim)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_cameras=False,
        export_lights=False,
    )
    return out_path


def build_all_cars(project_root: str | Path) -> list[Path]:
    root = Path(project_root)
    specs = json.loads((root / "assets/cars/car_specs.json").read_text(encoding="utf-8"))
    outputs: list[Path] = []
    for cls_key in ("gr4", "gr3", "gr1"):
        out_glb = root / f"assets/cars/{cls_key}.glb"
        build_car_class(cls_key, specs[cls_key], out_glb)
        outputs.append(out_glb)
    return outputs
