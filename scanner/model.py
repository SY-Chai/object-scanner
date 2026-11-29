"""Check, render and exercise the agent's MJCF object model.

The agent writes a complete <mujoco> file with one top-level body named "object" in
world coordinates. This module adds a tabletop and lights, puts a camera at every
captured wrist-camera pose, and renders the model from the same viewpoints as the real
images. Poke replays drive a mocap probe along a recorded poke so the model's hinges and
compliance can be compared with what the real object did.
"""

import io
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from scanner.robot import POKE_STANDOFF, Poke, View

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROBE_RADIUS = 0.008
SETTLE_SECONDS = 1.5
POKE_PHASE_SECONDS = 1.0


class ModelError(Exception):
    """The MJCF does not compile or breaks a scanner rule."""


@dataclass
class SettleReport:
    stable: bool
    max_drift_mm: float
    joints: dict[str, float]  # joint name -> settled position (deg for hinges, mm for slides)

    def summary(self) -> dict:
        return {
            "stable": self.stable,
            "object_drift_mm": self.max_drift_mm,
            "settled_joints": self.joints,
        }


def load_spec(path: Path) -> mujoco.MjSpec:
    try:
        spec = mujoco.MjSpec.from_file(str(path))
    except Exception as error:  # MuJoCo raises plain ValueError with parser text
        raise ModelError(f"MJCF parse error: {error}") from error
    top_level = [body.name for body in spec.worldbody.bodies]
    if top_level != ["object"]:
        raise ModelError(
            f'Expected exactly one top-level body named "object"; found {top_level}'
        )
    return spec


def _add_stage(spec: mujoco.MjSpec) -> None:
    spec.worldbody.add_geom(
        name="scanner_table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[1.0, 1.0, 0.05],
        rgba=[0.35, 0.35, 0.38, 1.0],
    )
    spec.worldbody.add_light(
        name="scanner_key",
        pos=[0.0, 0.0, 1.5],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )


def _add_cameras(spec: mujoco.MjSpec, views: list[View], fovy: float) -> None:
    for view in views:
        spec.worldbody.add_camera(
            name=f"view_{view.id}",
            pos=view.camera_position,
            quat=view.camera_quaternion_wxyz,
            fovy=fovy,
        )


def compile_model(
    path: Path, views: list[View], fovy: float, *, probe: bool = False
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = load_spec(path)
    _add_stage(spec)
    _add_cameras(spec, views, fovy)
    if probe:
        body = spec.worldbody.add_body(name="scanner_probe", mocap=True, pos=[0, 0, -1])
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[PROBE_RADIUS, 0, 0],
            rgba=[0.9, 0.9, 0.9, 1.0],
        )
    try:
        model = spec.compile()
    except Exception as error:
        raise ModelError(f"MJCF compile error: {error}") from error
    return model, mujoco.MjData(model)


def _joint_readout(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    readout = {}
    for joint_id in range(model.njnt):
        joint = model.joint(joint_id)
        address = int(joint.qposadr[0])
        kind = model.jnt_type[joint_id]
        if kind == mujoco.mjtJoint.mjJNT_HINGE:
            readout[joint.name or f"joint{joint_id}"] = round(
                float(np.degrees(data.qpos[address])), 1
            )
        elif kind == mujoco.mjtJoint.mjJNT_SLIDE:
            readout[joint.name or f"joint{joint_id}"] = round(
                float(data.qpos[address] * 1000), 1
            )
    return readout


def settle(model: mujoco.MjModel, data: mujoco.MjData) -> SettleReport:
    """Let the model rest under gravity: it should not explode, sink or fly off."""
    mujoco.mj_forward(model, data)
    object_id = model.body("object").id
    start = data.xpos[object_id].copy()
    drift = 0.0
    for _ in range(int(SETTLE_SECONDS / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)):
            return SettleReport(False, float("inf"), {})
        drift = max(drift, float(np.linalg.norm(data.xpos[object_id] - start)))
    return SettleReport(drift < 0.02, round(drift * 1000, 1), _joint_readout(model, data))


def render(
    model: mujoco.MjModel, data: mujoco.MjData, view_ids: list[int]
) -> dict[int, bytes]:
    images = {}
    with mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH) as renderer:
        for view_id in view_ids:
            renderer.update_scene(data, camera=f"view_{view_id}")
            buffer = io.BytesIO()
            Image.fromarray(renderer.render()).save(buffer, format="JPEG", quality=85)
            images[view_id] = buffer.getvalue()
    return images


def side_by_side(real: bytes, simulated: bytes, caption: str) -> bytes:
    """Real image left, model render right, labelled, at half resolution each."""
    left = Image.open(io.BytesIO(real)).convert("RGB").resize((320, 240))
    right = Image.open(io.BytesIO(simulated)).convert("RGB").resize((320, 240))
    canvas = Image.new("RGB", (640, 262), (20, 20, 20))
    canvas.paste(left, (0, 22))
    canvas.paste(right, (320, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 5), f"REAL  {caption}", fill=(255, 255, 255))
    draw.text((326, 5), "MODEL", fill=(255, 220, 120))
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def compare_views(
    path: Path, views: list[View], view_ids: list[int], fovy: float
) -> tuple[SettleReport, dict[int, bytes]]:
    model, data = compile_model(path, views, fovy)
    report = settle(model, data)
    renders = render(model, data, view_ids)
    by_id = {view.id: view for view in views}
    composites = {
        view_id: side_by_side(
            Path(by_id[view_id].image).read_bytes(), image, by_id[view_id].label
        )
        for view_id, image in renders.items()
    }
    return report, composites


def replay_poke(
    path: Path, views: list[View], poke: Poke, fovy: float
) -> tuple[dict, dict[str, bytes]]:
    """Drive a probe along the recorded poke in the model and render each phase."""
    model, data = compile_model(path, views, fovy, probe=True)
    settle(model, data)
    probe = model.body("scanner_probe").mocapid[0]
    direction = np.asarray(poke.direction)
    start = np.asarray(poke.contact_mm) / 1000 - POKE_STANDOFF * direction
    end = np.asarray(poke.commanded_end_mm) / 1000
    # WHY: The real arm stopped short when something resisted; replay the same commanded
    # path so the model's resistance shows up as penetration or motion instead.
    steps = int(POKE_PHASE_SECONDS / model.opt.timestep)
    by_id = {view.id: view for view in views}
    phase_images: dict[str, bytes] = {}
    readouts: dict[str, dict[str, float]] = {}

    def run_segment(origin: np.ndarray, target: np.ndarray) -> None:
        for step in range(steps):
            fraction = (step + 1) / steps
            data.mocap_pos[probe] = origin + fraction * (target - origin)
            mujoco.mj_step(model, data)

    def snapshot(phase: str) -> None:
        view_id = poke.views[phase]
        image = render(model, data, [view_id])[view_id]
        phase_images[phase] = side_by_side(
            Path(by_id[view_id].image).read_bytes(), image, by_id[view_id].label
        )
        readouts[phase] = _joint_readout(model, data)

    data.mocap_pos[probe] = start
    run_segment(start, start)
    snapshot("before")
    run_segment(start, end)
    snapshot("pressed")
    run_segment(end, start)
    run_segment(start, start)
    snapshot("after")
    return {"poke_id": poke.id, "model_joints_by_phase": readouts}, phase_images


def staged_copy(path: Path) -> Path:
    """The object on a lit tabletop, saved beside it so texture paths still resolve."""
    spec = load_spec(path)
    _add_stage(spec)
    output = path.with_name(f"{path.stem}_view.xml")
    output.write_text(spec.to_xml())
    return output


def twin_world(object_path: Path, environment: Path, output: Path) -> Path:
    """Merge the object into a RUA MuJoCo world so the simulated station can touch it."""
    world = mujoco.MjSpec.from_file(str(environment))
    piece = load_spec(object_path)
    frame = world.worldbody.add_frame()
    frame.attach_body(piece.body("object"), "twin_", "")
    output.write_text(world.to_xml())
    return output
