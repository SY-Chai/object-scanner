"""Turn the agent's Blender script into MuJoCo part meshes, and wire them into its MJCF.

The agent models the object in Blender (world millimetres, one object per rigid part)
because measured, beveled, boolean-cut meshes match a real object far better than MJCF
primitives, while separate parts keep the joints the pokes discovered. Blender runs
headless (scanner/blender_harness.py) and writes one OBJ per part in world metres.
Each part then gets collision pieces: the mesh itself when it is nearly convex (MuJoCo
collides a mesh as its convex hull), else a CoACD convex decomposition.

In the MJCF the agent writes <geom type="mesh" mesh="PART"/> inside whichever body the
part moves with, with no pos or quat. expand() declares the mesh assets, places each part
geom so its world-frame vertices land where they were modelled (at the joints' reference
positions), keeps the part geom for looks and mass, and adds hidden collision geoms.
"""

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

HARNESS = Path(__file__).with_name("blender_harness.py")
BLENDER_CANDIDATES = (
    "/Applications/Blender.app/Contents/MacOS/Blender",
    "blender",
)
BLENDER_SECONDS = 180
CONVEX_ENOUGH = 0.97  # mesh volume / hull volume above this: collide as the hull
COACD_THRESHOLD = 0.04  # concavity tolerance; lower is finer and slower
COACD_MAXIMUM_PIECES = 24
COLLISION_GROUP = 3  # hidden in the default viewer and renders
COLLISION_ATTRIBUTES = ("friction", "condim", "solref", "solimp", "priority", "margin", "gap")


class PartsError(Exception):
    """Blender could not build or export the parts."""


@dataclass
class Part:
    name: str
    visual: Path
    collision: list[Path]
    closed_solid: bool
    volume_mm3: float
    bbox_min_mm: list[float]
    bbox_max_mm: list[float]
    triangles: int
    area_mm2: float

    def summary(self) -> dict:
        size = [round(high - low, 2) for low, high in zip(self.bbox_min_mm, self.bbox_max_mm)]
        return {
            "bbox_min_mm": self.bbox_min_mm,
            "bbox_max_mm": self.bbox_max_mm,
            "size_mm": size,
            "volume_mm3": self.volume_mm3,
            "closed_solid": self.closed_solid,
            "triangles": self.triangles,
            "collision_pieces": len(self.collision),
        }


@dataclass
class PartsBuild:
    directory: Path
    parts: dict[str, Part] = field(default_factory=dict)

    def summary(self) -> dict:
        summary = {name: part.summary() for name, part in self.parts.items()}
        warnings = [
            f"{name} is not a closed solid: its mass uses its convex hull. Close the mesh "
            "(no holes, no loose faces) for exact mass and inertia."
            for name, part in self.parts.items()
            if not part.closed_solid
        ]
        return {"parts": summary, **({"warnings": warnings} if warnings else {})}


def blender_executable() -> str:
    configured = os.environ.get("SCANNER_BLENDER")
    for candidate in ((configured,) if configured else BLENDER_CANDIDATES):
        found = shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)
        if found:
            return found
    raise PartsError("Blender not found; install it or set SCANNER_BLENDER to its executable")


def build(script: str, directory: Path, cache: Path) -> PartsBuild:
    """Run the script in headless Blender and prepare every part it made."""
    directory.mkdir(parents=True, exist_ok=True)
    script_path = directory / "script.py"
    script_path.write_text(script)
    try:
        completed = subprocess.run(
            [
                blender_executable(), "-b", "--factory-startup",
                "--python", str(HARNESS), "--", str(script_path), str(directory),
            ],
            capture_output=True, text=True, timeout=BLENDER_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        raise PartsError(f"Blender took longer than {BLENDER_SECONDS} s") from error
    report_path = directory / "report.json"
    if not report_path.exists():
        tail = "\n".join((completed.stdout + completed.stderr).splitlines()[-15:])
        raise PartsError(f"Blender exited without a report:\n{tail}")
    report = json.loads(report_path.read_text())
    if "error" in report:
        raise PartsError(report["error"])
    result = PartsBuild(directory)
    for entry in report["parts"]:
        visual = directory / entry["file"]
        result.parts[entry["name"]] = Part(
            name=entry["name"],
            visual=visual,
            collision=_collision_pieces(visual, cache),
            closed_solid=entry["closed_solid"],
            volume_mm3=entry["volume_mm3"],
            bbox_min_mm=entry["bbox_min_mm"],
            bbox_max_mm=entry["bbox_max_mm"],
            triangles=entry["triangles"],
            area_mm2=entry["area_mm2"],
        )
    return result


def _collision_pieces(visual: Path, cache: Path) -> list[Path]:
    """Convex pieces for one part, cached by mesh content (CoACD takes seconds)."""
    import trimesh

    # Geometry only: UV seams split vertices, which would make a closed solid look open.
    mesh = trimesh.load(visual, force="mesh", process=False)
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    if mesh.is_watertight:
        hull_volume = mesh.convex_hull.volume
        if hull_volume > 0 and abs(mesh.volume) / hull_volume > CONVEX_ENOUGH:
            return [visual]
    digest = hashlib.sha256(visual.read_bytes()).hexdigest()[:16]
    pieces_directory = cache / digest
    pieces = sorted(pieces_directory.glob("piece_*.stl"))
    if pieces:
        return pieces
    import coacd

    coacd.set_log_level("error")
    hulls = coacd.run_coacd(
        coacd.Mesh(mesh.vertices, mesh.faces),
        threshold=COACD_THRESHOLD,
        max_convex_hull=COACD_MAXIMUM_PIECES,
    )
    pieces_directory.mkdir(parents=True, exist_ok=True)
    for index, (vertices, faces) in enumerate(hulls):
        trimesh.Trimesh(vertices, faces).export(pieces_directory / f"piece_{index:02d}.stl")
    return sorted(pieces_directory.glob("piece_*.stl"))


def part_geoms(spec: mujoco.MjSpec) -> list[mujoco.MjsGeom]:
    declared = {mesh.name for mesh in spec.meshes}
    return [
        geom
        for geom in spec.geoms
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.meshname not in declared
    ]


def expand(spec: mujoco.MjSpec, build: PartsBuild | None) -> None:
    """Declare part meshes, place part geoms and add their collision geoms, in place."""
    geoms = part_geoms(spec)
    if not geoms:
        return
    missing = sorted({g.meshname for g in geoms} - set(build.parts if build else ()))
    if missing:
        available = sorted(build.parts) if build else []
        raise PartsError(
            f"mesh geoms name parts the Blender script did not make: {missing}; "
            f"parts available: {available}"
        )
    used = {geom.meshname for geom in geoms}
    for name in used:
        part = build.parts[name]
        mesh = spec.add_mesh(name=name, file=str(part.visual.resolve()))
        mesh.inertia = (
            mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT
            if part.closed_solid
            else mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
        )
        for index, piece in enumerate(part.collision):
            spec.add_mesh(name=f"{name}__collision{index}", file=str(piece.resolve()))

    # Body poses at qpos0 (each joint at its ref), where the parts were modelled.
    for index, body in enumerate(spec.bodies):
        if index and not body.name:
            body.name = f"scanner_body{index}"
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for geom in geoms:
        body = geom.parent
        body_id = model.body(body.name).id
        position = data.xpos[body_id]
        rotation = data.xmat[body_id].reshape(3, 3)
        inverse_quaternion = np.zeros(4)
        mujoco.mju_negQuat(inverse_quaternion, data.xquat[body_id])
        geom.pos = -rotation.T @ position
        geom.quat = inverse_quaternion
        part = build.parts[geom.meshname]
        for index in range(len(part.collision)):
            piece = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"{geom.meshname}__collision{index}",
                pos=geom.pos,
                quat=geom.quat,
                group=COLLISION_GROUP,
                rgba=[0.3, 0.9, 0.3, 0.4],
                density=0,
                contype=geom.contype,
                conaffinity=geom.conaffinity,
            )
            for attribute in COLLISION_ATTRIBUTES:
                setattr(piece, attribute, getattr(geom, attribute))
        # The part geom keeps the look and the exact mass; the pieces take the contacts.
        geom.contype = 0
        geom.conaffinity = 0

