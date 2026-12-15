"""Blender bpy generator for all 10 FIA Grade 1 tracks (.glb exports).

Reads track_XX_data.json and constructs:
- Elevated/banked asphalt road ribbon with vertex-colored racing surface + white edge lines
- Raised red/white alternating FIA kerbs on corner apexes
- Runoff terrain aprons (grass / gravel / street curb)
- FIA Armco / concrete barriers
- Start/Finish overhead gantry + braking distance boards (150m/100m/50m)
- Bridge support pillars on Track 08 Figure-8 overpass
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import bpy
import bmesh
from mathutils import Matrix, Vector


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.collections):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def _make_mat(
    name: str,
    color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.85,
    use_vcol: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if use_vcol:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Col"
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = color
    return mat


def _build_ribbon_mesh(
    name: str,
    cross_sections: list[list[Vector]],
    colors: list[list[tuple[float, float, float, float]]] | None,
    closed: bool,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Create a swept ribbon mesh from ordered cross-section vertex rings."""
    bm = bmesh.new()
    vcol_layer = bm.loops.layers.color.new("Col") if colors is not None else None

    ring_verts: list[list[bmesh.types.BMVert]] = []
    for ring in cross_sections:
        ring_verts.append([bm.verts.new(p) for p in ring])

    n_rings = len(ring_verts)
    n_cols = len(ring_verts[0])
    seg_count = n_rings if closed else n_rings - 1

    for i in range(seg_count):
        j = (i + 1) % n_rings
        r0 = ring_verts[i]
        r1 = ring_verts[j]
        for k in range(n_cols - 1):
            face = bm.faces.new((r0[k], r1[k], r1[k + 1], r0[k + 1]))
            if vcol_layer is not None and colors is not None:
                c0a = colors[i][k]
                c1a = colors[j][k]
                c1b = colors[j][k + 1]
                c0b = colors[i][k + 1]
                loop_cols = (c0a, c1a, c1b, c0b)
                for loop, col in zip(face.loops, loop_cols):
                    loop[vcol_layer] = col

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


def _add_box_to_bm(bm: bmesh.types.BMesh, center: Vector, size: Vector, mat_rot: Matrix | None = None, mat_idx: int = 0) -> None:
    hx, hy, hz = size.x * 0.5, size.y * 0.5, size.z * 0.5
    local = [
        Vector((-hx, -hy, -hz)), Vector((hx, -hy, -hz)), Vector((hx, hy, -hz)), Vector((-hx, hy, -hz)),
        Vector((-hx, -hy, hz)), Vector((hx, -hy, hz)), Vector((hx, hy, hz)), Vector((-hx, hy, hz)),
    ]
    verts = [bm.verts.new(center + (mat_rot @ p if mat_rot is not None else p)) for p in local]
    for f_idx in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        f = bm.faces.new([verts[idx] for idx in f_idx])
        f.material_index = mat_idx


def build_track_from_json(json_path: str | Path, out_glb_path: str | Path) -> Path:
    """Build a single FIA Grade 1 track in Blender and export to .glb."""
    clear_scene()
    data: dict[str, Any] = json.loads(Path(json_path).read_text(encoding="utf-8"))

    pts = [Vector(p) for p in data["points"]]
    tans = [Vector(t) for t in data["tangents"]]
    norms = [Vector(n) for n in data["normals"]]
    binorms = [Vector(b) for b in data["binormals"]]
    w_left = data["w_left"]
    w_right = data["w_right"]
    runoff_l = data["runoff_left"]
    runoff_r = data["runoff_right"]
    runoff_t = data["runoff_type"]
    n_total = len(pts)

    # Subsample stride to keep Track 01-09 < 5 MB and Track 10 < 15 MB
    stride = 3 if n_total > 6000 else 2
    idxs = list(range(0, n_total, stride))

    # Materials
    mat_asphalt = _make_mat("Asphalt", (0.12, 0.12, 0.13, 1.0), roughness=0.82, use_vcol=True)
    mat_runoff = _make_mat("Runoff", (0.14, 0.34, 0.12, 1.0), roughness=0.95, use_vcol=True)
    mat_kerb = _make_mat("Kerb", (0.85, 0.1, 0.1, 1.0), roughness=0.68, use_vcol=True)
    mat_barrier = _make_mat("Barrier", (0.72, 0.74, 0.78, 1.0), metallic=0.65, roughness=0.45, use_vcol=True)
    mat_gantry = _make_mat("Gantry", (0.12, 0.13, 0.15, 1.0), metallic=0.4, roughness=0.4)
    mat_gantry_accent = _make_mat("GantryAccent", (0.88, 0.12, 0.12, 1.0), metallic=0.1, roughness=0.4)
    mat_board = _make_mat("BrakingBoard", (0.95, 0.95, 0.95, 1.0), roughness=0.4)

    # 1. Asphalt Road Surface (6 verts across width: L_edge, L_line_in, center, R_line_in, R_edge)
    road_rings: list[list[Vector]] = []
    road_cols: list[list[tuple[float, float, float, float]]] = []
    c_dark = (0.075, 0.078, 0.085, 1.0)
    c_asph = (0.105, 0.108, 0.116, 1.0)
    c_white = (0.88, 0.88, 0.88, 1.0)

    for i in idxs:
        p, n, b = pts[i], norms[i], binorms[i]
        wl, wr = float(w_left[i]), float(w_right[i])
        lift = b * 0.02
        ring = [
            p + n * (wl + 0.15) + lift,
            p + n * (wl - 0.12) + lift,
            p + n * (wl * 0.35) + lift,
            p - n * (wr * 0.35) + lift,
            p - n * (wr - 0.12) + lift,
            p - n * (wr + 0.15) + lift,
        ]
        col = [c_white, c_white, c_asph, c_asph, c_white, c_white]
        if i < 4:  # Start/finish line stripe
            col = [c_white] * 6
        road_rings.append(ring)
        road_cols.append(col)

    _build_ribbon_mesh("Track_Asphalt", road_rings, road_cols, closed=True, mat=mat_asphalt)

    # 2. Runoff & Terrain Skirt
    ro_rings: list[list[Vector]] = []
    ro_cols: list[list[tuple[float, float, float, float]]] = []
    c_grass = (0.09, 0.25, 0.08, 1.0)
    c_gravel = (0.48, 0.43, 0.35, 1.0)
    c_tarmac_ro = (0.14, 0.14, 0.16, 1.0)
    for i in idxs:
        p, n, b = pts[i], norms[i], binorms[i]
        wl, wr = float(w_left[i]), float(w_right[i])
        rl, rr = float(runoff_l[i]), float(runoff_r[i])
        rt = int(runoff_t[i])
        rc = c_tarmac_ro if rt == 4 else (c_gravel if rt == 3 else c_grass)
        ring = [
            p + n * (wl + rl + 6.0) - b * 0.35,
            p + n * (wl + rl) - b * 0.03,
            p + n * wl - b * 0.01,
            p - n * wr - b * 0.01,
            p - n * (wr + rr) - b * 0.03,
            p - n * (wr + rr + 6.0) - b * 0.35,
        ]
        ro_rings.append(ring)
        ro_cols.append([c_grass, rc, rc, rc, rc, c_grass])
    _build_ribbon_mesh("Track_Runoff", ro_rings, ro_cols, closed=True, mat=mat_runoff)

    # 3. Safety Barriers (Left & Right Armco / Street Walls)
    bar_l_rings, bar_l_cols = [], []
    bar_r_rings, bar_r_cols = [], []
    c_wall_a = (0.78, 0.78, 0.80, 1.0)
    c_wall_b = (0.75, 0.14, 0.14, 1.0) if data.get("is_street") else (0.58, 0.61, 0.66, 1.0)
    for step_idx, i in enumerate(idxs):
        p, n, b = pts[i], norms[i], binorms[i]
        wl, wr = float(w_left[i]), float(w_right[i])
        rl, rr = float(runoff_l[i]), float(runoff_r[i])
        c_w = c_wall_a if (step_idx % 2 == 0) else c_wall_b
        pl = p + n * (wl + rl)
        pr = p - n * (wr + rr)
        bar_l_rings.append([pl - b * 0.05, pl + b * 1.05, pl + n * 0.25 + b * 1.05])
        bar_l_cols.append([c_w, c_w, c_w])
        bar_r_rings.append([pr - n * 0.25 + b * 1.05, pr + b * 1.05, pr - b * 0.05])
        bar_r_cols.append([c_w, c_w, c_w])

    _build_ribbon_mesh("Barrier_Left", bar_l_rings, bar_l_cols, closed=True, mat=mat_barrier)
    _build_ribbon_mesh("Barrier_Right", bar_r_rings, bar_r_cols, closed=True, mat=mat_barrier)

    # 4. FIA Red/White Kerbs
    ds = float(data["ds_m"])
    kerb_bm = bmesh.new()
    vcol_k = kerb_bm.loops.layers.color.new("Col")
    for kz in data.get("kerb_zones", []):
        i0 = int(round(kz["s_start"] / ds)) % n_total
        i1 = int(round(kz["s_end"] / ds)) % n_total
        k_idxs = list(range(i0, i1 + 1, 2)) if i0 <= i1 else list(range(i0, n_total, 2)) + list(range(0, i1 + 1, 2))
        if len(k_idxs) < 2:
            continue
        side_sign = 1.0 if kz["side"] == "left" else -1.0
        kw = float(kz.get("width", 1.2))
        kh = float(kz.get("height", 0.04))
        prev_v = None
        for seg_n, idx in enumerate(k_idxs):
            p, n, b = pts[idx], norms[idx], binorms[idx]
            edge = float(w_left[idx]) if side_sign > 0 else float(w_right[idx])
            v_in = kerb_bm.verts.new(p + n * (side_sign * edge) + b * 0.025)
            v_out = kerb_bm.verts.new(p + n * (side_sign * (edge + kw)) + b * (0.025 + kh))
            if prev_v is not None:
                col = (0.88, 0.08, 0.08, 1.0) if (seg_n % 2 == 0) else (0.94, 0.94, 0.94, 1.0)
                f = kerb_bm.faces.new((prev_v[0], v_in, v_out, prev_v[1]) if side_sign > 0 else (prev_v[1], v_out, v_in, prev_v[0]))
                for lp in f.loops:
                    lp[vcol_k] = col
            prev_v = (v_in, v_out)

    k_mesh = bpy.data.meshes.new("FIA_Kerbs_Mesh")
    kerb_bm.to_mesh(k_mesh)
    kerb_bm.free()
    k_obj = bpy.data.objects.new("FIA_Kerbs", k_mesh)
    k_obj.data.materials.append(mat_kerb)
    bpy.context.collection.objects.link(k_obj)

    # 5. Start/Finish Gantry + Braking Boards + Track 08 Overpass Pillars
    props_bm = bmesh.new()
    p0, t0, n0, b0 = pts[0], tans[0], norms[0], binorms[0]
    span = float(w_left[0] + w_right[0]) + 3.0
    rot0 = Matrix((t0, n0, b0)).transposed()
    _add_box_to_bm(props_bm, p0 + n0 * (span * 0.5) + b0 * 3.0, Vector((0.6, 0.6, 6.0)), rot0, 0)
    _add_box_to_bm(props_bm, p0 - n0 * (span * 0.5) + b0 * 3.0, Vector((0.6, 0.6, 6.0)), rot0, 0)
    _add_box_to_bm(props_bm, p0 + b0 * 5.8, Vector((1.2, span + 1.0, 1.2)), rot0, 1)

    for bz_s in data.get("braking_zones", []):
        for offset_m in (0.0, 50.0):
            bi = int(round(((bz_s + offset_m) % data["length_m"]) / ds)) % n_total
            bp, bt, bn, bb = pts[bi], tans[bi], norms[bi], binorms[bi]
            brot = Matrix((bt, bn, bb)).transposed()
            side = 1.0 if (bi % 2 == 0) else -1.0
            ew = float(w_left[bi]) if side > 0 else float(w_right[bi])
            _add_box_to_bm(props_bm, bp + bn * (side * (ew + 1.8)) + bb * 1.1, Vector((0.25, 1.4, 0.9)), brot, 2)

    if data.get("is_figure8"):
        for i in idxs:
            if pts[i].z > 4.5 and (i % 12 == 0):
                p = pts[i]
                h = p.z
                _add_box_to_bm(props_bm, Vector((p.x, p.y, h * 0.5 - 0.2)), Vector((1.4, 2.2, h)), None, 0)

    props_mesh = bpy.data.meshes.new("Track_Props_Mesh")
    props_bm.to_mesh(props_mesh)
    props_bm.free()
    props_obj = bpy.data.objects.new("Track_Props", props_mesh)
    for m in (mat_gantry, mat_gantry_accent, mat_board):
        props_obj.data.materials.append(m)
    bpy.context.collection.objects.link(props_obj)

    out = Path(out_glb_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_vertex_color="MATERIAL",
        export_cameras=False,
        export_lights=False,
    )
    return out
