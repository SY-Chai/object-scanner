"""Run inside Blender: build the agent's parts, then export each one as a mesh.

Usage (scanner/parts.py does this):
    Blender -b --factory-startup --python blender_harness.py -- SCRIPT OUTPUT_DIR

The agent's script starts from an empty scene and models the object in world
millimetres (1 Blender unit = 1 mm, table at Z = 0). Every visible mesh-like object is
one part. The agent's scene is saved as OUTPUT_DIR/scene.blend, modifiers still live,
so it can be opened and edited. Each part is then frozen (modifiers applied), given an
automatic UV layout for the photo textures (scanner/texture.py), triangulated, converted
to metres and written to OUTPUT_DIR/NAME.obj. report.json lists each part's size,
volume, surface area and whether it is a closed solid.

This file runs in Blender's bundled Python, so it imports only bpy and the standard
library, never the scanner package.
"""

import json
import math
import re
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
import mathutils

MESH_LIKE = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
MAXIMUM_TRIANGLES = 150_000  # MuJoCo refuses meshes above 200,000 faces
UV_ANGLE_LIMIT = math.radians(66)  # Smart UV Project: faces bent more than this split islands
UV_ISLAND_MARGIN = 0.01


def write_obj(path: Path, bm: bmesh.types.BMesh) -> None:
    """Triangulated OBJ in metres with one UV per face corner."""
    uv_layer = bm.loops.layers.uv.active
    bm.verts.index_update()
    lines = [f"v {v.co.x / 1000:.7f} {v.co.y / 1000:.7f} {v.co.z / 1000:.7f}" for v in bm.verts]
    for face in bm.faces:
        for loop in face.loops:
            u, v = loop[uv_layer].uv
            lines.append(f"vt {u:.6f} {v:.6f}")
    texcoord = 0
    for face in bm.faces:
        corners = []
        for vertex in face.verts:
            texcoord += 1
            corners.append(f"{vertex.index + 1}/{texcoord}")
        lines.append("f " + " ".join(corners))
    path.write_text("\n".join(lines) + "\n")


def frozen_parts() -> list[tuple[str, bpy.types.Object]]:
    """A modifier-free world-space mesh object for each visible part of the agent's scene."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    frozen, seen = [], set()
    for obj in list(bpy.context.scene.objects):
        if obj.type not in MESH_LIKE or obj.hide_render or obj.hide_get():
            continue
        name = re.sub(r"[^A-Za-z0-9_]", "_", obj.name)
        if name in seen:
            raise ValueError(f"two parts are both named {name!r}; give each object its own name")
        seen.add(name)
        evaluated = obj.evaluated_get(depsgraph)
        bm = bmesh.new()
        bm.from_mesh(evaluated.to_mesh())
        bm.transform(evaluated.matrix_world)
        evaluated.to_mesh_clear()
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        if not bm.faces:
            bm.free()
            raise ValueError(f"part {name!r} has no faces")
        mesh = bpy.data.meshes.new(f"{name}__export")
        bm.to_mesh(mesh)
        bm.free()
        frozen.append((name, mesh))
    if not frozen:
        raise ValueError("the script made no visible mesh objects")
    # scene.blend already holds the agent's editable scene; unwrap the frozen copies alone.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    collection = bpy.context.scene.collection
    objects = []
    for name, mesh in frozen:
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        objects.append((name, obj))
    for _, obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0][1]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=UV_ANGLE_LIMIT, island_margin=UV_ISLAND_MARGIN, scale_to_bounds=False
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    return objects


def export_parts(output: Path) -> list[dict]:
    parts = []
    for name, obj in frozen_parts():
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        if len(bm.faces) > MAXIMUM_TRIANGLES:
            count = len(bm.faces)
            bm.free()
            raise ValueError(
                f"part {name!r} has {count} triangles; keep each part under "
                f"{MAXIMUM_TRIANGLES} (lower subdivision levels or segment counts)"
            )
        closed = all(edge.is_manifold for edge in bm.edges)
        volume = bm.calc_volume(signed=True) if closed else 0.0
        if volume < 0:  # normals point inward: flip so MuJoCo sees a positive volume
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
            volume = -volume
        corners = [vertex.co for vertex in bm.verts]
        low = [min(c[i] for c in corners) for i in range(3)]
        high = [max(c[i] for c in corners) for i in range(3)]
        write_obj(output / f"{name}.obj", bm)
        parts.append(
            {
                "name": name,
                "file": f"{name}.obj",
                "triangles": len(bm.faces),
                "closed_solid": closed,
                "volume_mm3": round(volume, 1),
                "area_mm2": round(sum(face.calc_area() for face in bm.faces), 1),
                "bbox_min_mm": [round(value, 2) for value in low],
                "bbox_max_mm": [round(value, 2) for value in high],
            }
        )
        bm.free()
    return parts


def main() -> None:
    arguments = sys.argv[sys.argv.index("--") + 1 :]
    script, output = Path(arguments[0]), Path(arguments[1])
    output.mkdir(parents=True, exist_ok=True)
    report: dict
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        units = bpy.context.scene.unit_settings
        units.system, units.scale_length, units.length_unit = "METRIC", 0.001, "MILLIMETERS"
        namespace = {
            "__name__": "__main__",
            "bpy": bpy,
            "bmesh": bmesh,
            "math": math,
            "mathutils": mathutils,
            "Vector": mathutils.Vector,
            "Matrix": mathutils.Matrix,
            "Euler": mathutils.Euler,
        }
        exec(compile(script.read_text(), "blender_script.py", "exec"), namespace)
        if bpy.context.object and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"), check_existing=False)
        report = {"parts": export_parts(output)}
    except Exception:
        # Keep the agent's own frames: the harness frames above them are noise to it.
        report = {"error": traceback.format_exc(limit=-4)}
    (output / "report.json").write_text(json.dumps(report, indent=2))


main()
