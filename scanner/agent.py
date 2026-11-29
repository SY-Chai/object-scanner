"""The agent loop (Gemini or OpenAI): look, poke, model in Blender + MJCF, compare against reality, repeat."""

import asyncio
import base64
import json
import shutil
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from scanner import fixed_camera
from scanner import model as mjcf
from scanner import parts, texture
import math

from hebbian_rua.client.contract.station_api import ApproachDirection, GraspOrientation

from scanner.robot import JAW_YAWS, PUSH_SPEED, TRAVEL_SPEED, MotionRefused, ScannerRobot

SYSTEM_PROMPT = """\
You are a real-to-sim modelling agent controlling an SO-101 robot arm with a wrist camera.
Your job: build an accurate, interactive MuJoCo (MJCF) model of the object on the table,
including its shape, size, colours/texture, articulation (hinges, slides) and compliance.

FRAME (millimetres in tool arguments): +X forward from the arm base, +Y left, +Z up,
tabletop at Z = 0. The object sits roughly at {target_mm}. capture_view aims the wrist CAMERA
at a point; the arm is a small 5-DOF arm, so it views best looking outward from its base
at camera elevations 35..80 and ~170 mm range. It always looks outward from its base, so
heading offsets barely change the view. The result reports
the achieved elevation and aim error. Refused viewpoints are normal: try another.
capture_scene_cameras photographs fixed cameras. A calibrated one (for example a camera
in front of the arm, facing it) sees the object's far side at any size; its views are
real views like the wrist's, so include them in write_model compare_view_ids.
pick_and_show sees every side of objects too tall to orbit. Assume every loose object can be
lifted, whatever its size or weight: use it for the bottom of anything that is not taped
down. A short object is gripped from above (fingertips at most ~73 mm up, so it holds the
top 32 mm) and turned in front of the calibrated fixed cameras. A taller one is gripped
from the side at about half its height (or pass side true) and tipped so its bottom,
flanks and back each face the fixed camera. Then it is put back. Measure its centre and width carefully first; a
grasp off by more than ~10 mm can miss or knock it over. In the held views the arm and
fingers cover part of the object and it may lean a few degrees in the soft jaws, so trust
them for which features are on which side more than for exact sizes. A soft object wider
than the jaws (a plush toy) can be held by one narrow part instead: give that part's
centre, top and width (under ~65 mm across the jaws, i.e. along Y on the centre line; a
limb or ear sticking out toward or away from the base is ideal) and set grip_part true.
It is lifted clear so the rest hangs; use those views for coverage and for which features
are where, not for shape. If
put_back_scene_change_percent is above ~2 the object did not go back exactly: re-survey.
orbit_view also sees the far side and flanks: the gripper points straight down over the object
and the wrist roll swings the camera around it at ~65 deg elevation, ~150 mm away. Azimuth
0 = camera beyond the object (+X) looking back at its far face, 90 = its +Y (left) side,
180 = its near face; roughly -65..-115 (the -Y side) is out of reach. It needs the object's
top below ~60 mm so the open fingers clear it; the open jaw shows in the lower left of
those images, and the far face is low in the frame.

FREE MANIPULATION (compose any grip or motion yourself; the tools above are shortcuts)
- arm_state reads the tool pose; preview_poses checks reachability without moving; move_to
  goes to any pose; move_joints sets joints (relative true to nudge, e.g. only the wrist
  roll, the 5th joint); gripper opens/closes; go_ready returns to the ready pose.
- A pose is tool position (mm) + approach (unit vector palm -> fingertips, the direction
  the fingers point) + jaw_yaw_deg (world-frame rotation of the jaws about the approach;
  yaw+90 gives the perpendicular closing line). The tool point is the fixed jaw's inner
  face at the fingertips. Results report jaw_closing_axis (tool +X); the swinging jaw
  closes toward the fixed one along -jaw_closing_axis, so to grip something W mm wide
  centred at C put the tool at C + (W/2 + 4 mm) * jaw_closing_axis with the jaws open,
  then close. Jaws open ~70 mm; fingers are ~35 mm long. Opening 1 = fully open.
- The arm is 5-DOF: the approach must lie in the vertical plane through the shoulder pan
  axis at (39, 0) mm and the tool point. So for a tool at (x, y, z) use an approach whose
  horizontal part is along (x - 39, y), tilted anywhere from straight down through
  horizontal to upward; any other heading is unreachable. Straight down reaches
  only ~73 mm high; horizontal reaches ~80 mm high at 28 cm out. Always preview first.
- Closing on the object starts HOLDING it (the reply says grasped). While holding, any
  lift, tilt, roll or swing is fine: capture_scene_cameras photos become views of the
  object in its original place, so show each unseen face (bottom, flanks, back) to the
  fixed camera and photograph it. Keep the whole object above the mat while moving it.
  capture_view, orbit_view, poke and pick_and_show are refused while holding. Check each
  held photo: if the object did not move with the jaws (it slipped or still rests on the
  mat), call drop_views on those photos. Grip firmly (opening 0) on a part the jaws can
  wrap, and lift a little first to confirm it comes up.
- To put it back, return to where you grasped it, open, and back away along the approach.
  If it moved while held, later photos may show it elsewhere: textures keep only the
  photos up to the release, so call write_model right after.
- speed: slow (default, for contact and holding) or normal (free travel). expectation: one
  sentence of what the cameras should see during the move; a fast watcher stops the arm
  if the scene disagrees.

WORKFLOW
1. Survey: capture_view from several elevations (e.g. 85, 60, 35). If the object is
   under ~60 mm tall, orbit_view at azimuths such as 0, 60, 120, -150 to see its far side
   and flanks. Also call capture_scene_cameras for fixed cameras. Estimate dimensions in mm
   from multiple views; the camera poses are given so you can triangulate.
2. Hypothesise parts and joints. Test each hypothesis physically with poke: push lids,
   doors, buttons, flaps; press soft regions. Compare before/pressed/after images:
   - part rotated then returned -> spring-loaded hinge; stayed -> free hinge with friction.
   - shortfall_mm large with outcome stopped_short -> rigid contact; small shortfall and
     visible dent -> compliant/soft.
   Keep pokes gentle (depth 5-20 mm). Never poke the table directly.
{placement_workflow}3. Model: write_model with a Blender script that builds the geometry and an MJCF file that
   gives it physics. Then study the REAL | MODEL composites and the part sizes it reports,
   and fix size, shape, position and joint errors. Use replay_poke to check that joints, ranges, stiffness and damping
   reproduce what the real object did. Iterate until renders and replays match closely.
4. Cover every surface before finishing. write_model reports surface_seen_percent for
   each part, and finish is refused while a part is below the required percentage. The
   top needs a capture_view at elevation 85, the sides need orbit_view around the
   object, and the bottom needs pick_and_show with show_underside true. Textures use
   every photo taken so far, so take the missing view and call write_model again.
5. finish with a short report of the parts, joints and remaining uncertainty.

BLENDER RULES (write_model blender_script; geometry)
- Python run in headless Blender with bpy, bmesh, math, mathutils, Vector, Matrix, Euler
  already imported. The scene starts empty. Build geometry only: no files, no rendering.
- WORLD MILLIMETRES: 1 Blender unit = 1 mm, same frame as the tools, table at Z = 0. Model
  every part where it sits in the photos, at the measured size.
- One object per rigid part. Anything that moves relative to the rest (lid, door, button,
  slider) MUST be its own object. Split a rigid part into several objects only to give
  regions different colours. Object names become part names ([A-Za-z0-9_]).
- Model the real shape: bpy.ops.mesh.primitive_*_add (cube, cylinder, uv_sphere, cone,
  torus), then modifiers: BEVEL for rounded edges, BOOLEAN (solver "EXACT") for holes,
  slots and cavities, SOLIDIFY for thin walls, SCREW for turned (lathe) profiles,
  ARRAY for repeats; or bmesh for custom profiles. Modifiers are applied on export. Hide
  boolean cutters with obj.hide_render = True.
- Make each part a closed solid (watertight): it then gets exact mass and inertia.
- The result lists every part's bounding box and size in mm: check them against your
  measurements.
- Do not UV-unwrap or texture anything: the scanner projects the real photos onto every
  part automatically. The result reports how much of each part's surface the photos saw.

MJCF RULES (write_model mjcf; physics)
- A complete <mujoco> file. Use <compiler angle="degree"/>. Metres inside MJCF.
- Exactly one top-level body named "object", placed in WORLD coordinates (pos on the table).
  Do not add a floor or lights; the scanner adds them. {placement_mjcf}
- Each Blender part appears as <geom type="mesh" mesh="PART_NAME" .../> inside the body it
  moves with. Do not declare the mesh assets and give these geoms NO pos or quat: the
  scanner places each part exactly where you modelled it and adds convex collision pieces.
  Set density (kg/m^3) or mass, and friction on the part geom. Do not set material or
  rgba on part geoms: their colours come from the photos. Textures are projected from the
  compare_view_ids views (default: every survey view), so when the object has moved, list
  only views that show it where it is now.
- Child bodies + <joint type="hinge|slide" pos=".." axis=".." range=".." damping=".."
  stiffness=".." springref=".."/> for articulation. Put a child body's origin on its joint
  (for a hinge, a point on the hinge axis), relative to its parent body, unrotated. The
  Blender pose of a part is its pose with every joint at its ref (default 0): if you
  modelled a lid open by 30 degrees, give its hinge ref="30".
- Rigid geometry comes from Blender, not MJCF primitives. A blender_script is needed
  only when the geometry changes: write_model without one reuses the last parts.
- Deformable parts: <flexcomp> (e.g. type="grid" dim="2" for cloth, type="box"/"ellipsoid" with
  dim="3" for soft solids) with <elasticity young=".." poisson=".." damping=".."/>.

Be efficient: every robot motion takes real time. Explain your reasoning briefly before
each tool call.
"""


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


VECTOR = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

TOOL_SPECS = [
    (
        "capture_view",
        "Move the wrist camera to look at a point and take a photo. Returns the image and "
        "the camera pose. Refused if the arm cannot reach the viewpoint.",
        _schema(
            {
                "target_mm": VECTOR | {"description": "World point to look at, mm."},
                "elevation_deg": {
                    "type": "number",
                    "description": "Camera look-down angle, 20..85; 90 = top-down.",
                },
                "heading_offset_deg": {"type": "number", "description": "-30..30, default 0."},
                "distance_mm": {
                    "type": "number",
                    "description": "Camera to target distance, 140..220, default 170.",
                },
                "label": {"type": "string"},
            },
            ["target_mm", "elevation_deg", "label"],
        ),
    ),
    (
        "orbit_view",
        "Look at the object from another side: gripper straight down over it, wrist roll "
        "sets where the camera sits around it. Only for objects whose top is below ~60 mm. "
        "Refused azimuths report the reachable range.",
        _schema(
            {
                "center_xy_mm": {
                    "type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                    "description": "Object centre [x, y] in mm.",
                },
                "object_top_mm": {
                    "type": "number",
                    "description": "Height of the object's highest point, mm (clearance check).",
                },
                "azimuth_deg": {
                    "type": "number",
                    "description": "Camera position around the object: 0 far side (+X), 90 left "
                    "(+Y), 180 near side (toward the arm base).",
                },
                "label": {"type": "string"},
            },
            ["center_xy_mm", "object_top_mm", "azimuth_deg", "label"],
        ),
    ),
    (
        "pick_and_show",
        "Grasp the object from above, lift it a few mm, turn it in front of the calibrated "
        "fixed cameras and put it back; objects too tall to grip from above are gripped from the "
        "side and tipped to show their bottom, flanks and back. Returns views of the object in "
        "its ORIGINAL place (the scanner undoes the motion), so use them in write_model "
        "compare_view_ids. For any loose object, any weight. The jaws open 70 mm: give the "
        "narrowest horizontal width across them, or hold a soft object by a narrow part "
        "(set grip_part).",
        _schema(
            {
                "center_xy_mm": {
                    "type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                    "description": "Object centre [x, y] in mm, as measured from your views.",
                },
                "object_top_mm": {"type": "number", "description": "Height of its top, mm."},
                "width_mm": {
                    "type": "number",
                    "description": "Its width across the line from the arm base (along Y on the "
                    "centre line), mm: the jaws close across this.",
                },
                "angles_deg": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Turns to photograph, counterclockwise seen from above. "
                    "Default [0, 90, 180, 240]; the wrist allows about 0..250.",
                },
                "depth_mm": {
                    "type": "number",
                    "description": "Its size along the line from the arm base, mm (default: "
                    "width_mm). Used by the side grip so the palm stops short of the near face.",
                },
                "side": {
                    "type": "boolean",
                    "description": "Grip from the side even if a top grip would reach.",
                },
                "grip_part": {
                    "type": "boolean",
                    "description": "The centre, top and width given are of one narrow part "
                    "(limb, ear, head, tag) of a soft object too wide to grip whole. It is "
                    "lifted higher so the rest hangs clear of the table.",
                },
                "show_underside": {
                    "type": "boolean",
                    "description": "Also lift the object and tip its bottom toward the "
                    "fixed camera for one photo of the underside before putting it back.",
                },
            },
            ["center_xy_mm", "object_top_mm", "width_mm"],
        ),
    ),
    (
        "arm_state",
        "Current tool pose (position, approach, jaw_closing_axis), joints, gripper opening, "
        "efforts and whether an object is held. No motion.",
        _schema({}, []),
    ),
    (
        "preview_poses",
        "Check up to 64 poses without moving: reachable, errors, joints, resulting approach "
        "and jaw_closing_axis. Give jaw_yaw_deg null to try 0, 90, 180 and 270.",
        _schema(
            {"poses": {"type": "array", "maxItems": 64, "items": _schema(
            {
                "position_mm": VECTOR | {"description": "Tool point, world mm."},
                "approach": VECTOR | {"description": "Unit vector palm -> fingertips."},
                "jaw_yaw_deg": {"type": ["number", "null"], "description": "Jaw yaw, world frame, deg; null tries all four."},
            },
            ["position_mm", "approach"],
        )}},
            ["poses"],
        ),
    ),
    (
        "move_to",
        "Move the tool to any pose (see FREE MANIPULATION). Holds the object along if held.",
        _schema(
            {
                "position_mm": VECTOR | {"description": "Tool point, world mm."},
                "approach": VECTOR | {"description": "Unit vector palm -> fingertips."},
                "jaw_yaw_deg": {"type": "number"},
                "speed": {"type": "string", "enum": ["slow", "normal"]},
                "expectation": {"type": "string"},
            },
            ["position_mm", "approach", "jaw_yaw_deg", "expectation"],
        ),
    ),
    (
        "move_joints",
        "Move to joint angles in degrees: shoulder_pan, shoulder_lift, elbow_flex, "
        "wrist_flex, wrist_roll. relative true adds them to the current angles (e.g. "
        "[0,0,0,0,90] rolls the wrist 90 deg).",
        _schema(
            {
                "joints_deg": {"type": "array", "items": {"type": "number"}, "minItems": 5, "maxItems": 5},
                "relative": {"type": "boolean"},
                "speed": {"type": "string", "enum": ["slow", "normal"]},
                "expectation": {"type": "string"},
            },
            ["joints_deg", "expectation"],
        ),
    ),
    (
        "gripper",
        "Set the jaw opening, 0 closed .. 1 fully open (~70 mm). Closing on the object "
        "starts holding it; opening while holding releases it.",
        _schema(
            {"opening": {"type": "number"}, "expectation": {"type": "string"}},
            ["opening", "expectation"],
        ),
    ),
    (
        "drop_views",
        "Exclude views from textures, e.g. held photos where the object slipped and did not "
        "move with the gripper. Stops tracking a held object. object_moved true also starts "
        "a fresh survey (only photos from now on are used) when the object now rests "
        "somewhere else.",
        _schema(
            {
                "view_ids": {"type": "array", "items": {"type": "integer"}},
                "reason": {"type": "string"},
                "object_moved": {"type": "boolean"},
            },
            ["view_ids", "reason"],
        ),
    ),
    (
        "go_ready",
        "Move to the ready pose (gripper up over the base). Carries a held object along.",
        _schema({}, []),
    ),
    (
        "capture_scene_cameras",
        "Photos from every fixed (non-wrist) camera, e.g. a camera facing the arm. No arm "
        "motion. Calibrated cameras become views with known poses, so write_model can render "
        "the model from them; call it again after the object or a part moves.",
        _schema({}, []),
    ),
    (
        "poke",
        "Push the closed gripper tip into the object at a contact point along a direction, "
        "then retreat. Returns before/pressed/after images, whether the arm stopped short "
        "(resistance) and the shortfall in mm.",
        _schema(
            {
                "contact_mm": VECTOR | {"description": "Surface point to touch, mm."},
                "direction": VECTOR | {"description": "Push direction (world), e.g. [0,0,-1]."},
                "depth_mm": {"type": "number", "description": "Push past contact, 3..30."},
                "label": {"type": "string"},
            },
            ["contact_mm", "direction", "depth_mm", "label"],
        ),
    ),
    (
        "write_model",
        "Build the object's part meshes in Blender (when blender_script is given), compile "
        "the MJCF that uses them, settle it under gravity and render it from captured "
        "viewpoints beside the real images. Reports each part's size in mm.",
        _schema(
            {
                "blender_script": {
                    "type": "string",
                    "description": "bpy script that models the parts in world millimetres. "
                    "Omit to reuse the parts from the last script.",
                },
                "mjcf": {
                    "type": "string",
                    "description": "Complete <mujoco> XML using the parts as mesh geoms.",
                },
                "compare_view_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Views to render (default: up to 4 survey views).",
                },
            },
            ["mjcf"],
        ),
    ),
    (
        "replay_poke",
        "Replay a recorded real poke on the current model with a probe and show REAL | MODEL "
        "for each phase plus model joint positions.",
        _schema({"poke_id": {"type": "integer"}}, ["poke_id"]),
    ),
    (
        "finish",
        "End the scan with a report.",
        _schema({"report": {"type": "string"}}, ["report"]),
    ),
]

MAX_FINISH_REFUSALS = 3
MOVED_SCENE_CHANGE_PERCENT = 2.0

PLACEMENT = {
    # loose object: (workflow note, MJCF rule)
    True: (
        """   The object is LOOSE on the table, not fixed: a poke can slide or tip it.
   - Press DOWN on top surfaces (direction close to [0,0,-1]); downward pressure pins it to
     the table. Sideways pushes slide it: avoid them unless nothing else tests a joint,
     and then push low and shallow (<= 8 mm).
   - Every poke reports scene_change_percent (before vs after photo, same camera pose).
     Near 0: everything returned. Large (> ~3): something moved. Look at the images: a
     part that stayed displaced is a joint finding; if the whole object shifted, the
     earlier views no longer show it where it is now. Re-survey with a few views and only
     use views captured after the move in write_model compare_view_ids.
""",
        "The object is loose, so give the \"object\" body a <freejoint/> and "
        "realistic masses: settle then checks that it rests stably on the table.",
    ),
    False: (
        "   The object is fixed to the table: do not use pick_and_show.\n",
        "The object is fixed to the table: do not add a freejoint.",
    ),
}
KEEP_IMAGE_MESSAGES = 5
PROVIDERS = ("gemini", "openai")
NUDGE = "Continue with a tool call, or call finish."
LONG_ARGUMENTS = {"mjcf", "blender_script"}  # saved in the run's model directory instead


class ScannerAgent:
    def __init__(
        self,
        robot: ScannerRobot,
        model_name: str,
        target_mm: list[float],
        fovy: float,
        run_directory: Path,
        provider: str = "gemini",
        loose_object: bool = True,
        min_coverage: float = 85.0,
    ) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}")
        self.robot = robot
        self.model_name = model_name
        self.provider = provider
        self.loose_object = loose_object
        self.target_mm = target_mm
        self.fovy = fovy
        self.run_directory = run_directory
        self.model_directory = run_directory / "model"
        self.model_directory.mkdir(parents=True, exist_ok=True)
        self.model_path: Path | None = None
        self.model_versions = 0
        self.parts: parts.PartsBuild | None = None
        self.parts_builds = 0
        self.report: str | None = None
        self.min_coverage = min_coverage
        self.coverage: dict[str, float] = {}
        self.finish_refusals = 0
        self.fresh_from = 0
        self.texture_until: int | None = None  # views from here on show a moved object
        self.dropped_views: set[int] = set()  # e.g. "held" photos taken after a slip
        self.log = (run_directory / "transcript.md").open("a")

    def _instructions(self) -> str:
        workflow, mjcf_rule = PLACEMENT[self.loose_object]
        return SYSTEM_PROMPT.format(
            target_mm=self.target_mm, placement_workflow=workflow, placement_mjcf=mjcf_rule
        )

    # ----- tools -------------------------------------------------------------------
    async def capture_view(self, target_mm, elevation_deg, label, heading_offset_deg=0.0, distance_mm=170.0):
        self._refuse_while_holding("capture_view")
        view = await self.robot.look_at(
            np.asarray(target_mm, dtype=float) / 1000,
            float(elevation_deg),
            float(heading_offset_deg),
            float(distance_mm) / 1000,
            label,
        )
        return view.summary() | {"aim": view.request}, [(f"view {view.id}: {label}", Path(view.image).read_bytes())]

    async def orbit_view(self, center_xy_mm, object_top_mm, azimuth_deg, label):
        self._refuse_while_holding("orbit_view")
        view = await self.robot.orbit_view(
            np.asarray(center_xy_mm, dtype=float)[:2] / 1000,
            float(object_top_mm) / 1000,
            float(azimuth_deg),
            label,
        )
        return view.summary() | {"orbit": view.request}, [(f"view {view.id}: {label}", Path(view.image).read_bytes())]

    async def pick_and_show(
        self, center_xy_mm, object_top_mm, width_mm, angles_deg=None, show_underside=False,
        grip_part=False, depth_mm=None, side=False,
    ):
        self._refuse_while_holding("pick_and_show")
        cameras = [
            camera
            for name in await self.robot.station.camera_names()
            if name != self.robot.wrist_camera and (camera := fixed_camera.load(name))
        ]
        if not cameras:
            return {
                "error": "no calibrated fixed camera; the operator must run "
                "`scanner calibrate --camera NAME` first. Use orbit_view or capture_view."
            }, []
        views, report = await self.robot.pick_and_show(
            np.asarray(center_xy_mm, dtype=float)[:2] / 1000,
            float(object_top_mm) / 1000,
            float(width_mm) / 1000,
            [float(angle) for angle in (angles_deg or [0, 90, 180, 240])],
            cameras,
            "held",
            show_underside=bool(show_underside),
            grip_part=bool(grip_part),
            depth=float(depth_mm) / 1000 if depth_mm else None,
            side=bool(side),
        )
        images = [(f"view {view.id}: {view.label}", Path(view.image).read_bytes()) for view in views]
        if (report.get("put_back_scene_change_percent") or 0.0) > MOVED_SCENE_CHANGE_PERCENT:
            # Held views match the pose before the grasp; later photos would not.
            self.texture_until = len(self.robot.views)
            report["object_moved"] = (
                "It did not go back exactly. Textures keep the photos taken up to now and "
                "ignore later ones, so call write_model now rather than taking more views."
            )
        return report | {"view_summaries": [view.summary() for view in views]}, images

    # ---- Free manipulation -------------------------------------------------------------

    @staticmethod
    def _orientation(approach, jaw_yaw_deg) -> GraspOrientation:
        direction = np.asarray(approach, dtype=float)
        direction = direction / np.linalg.norm(direction)
        return GraspOrientation(
            approach=ApproachDirection(direction.tolist()),
            jaw_yaw_radians=math.radians(float(jaw_yaw_deg)),
        )

    @staticmethod
    def _speed(speed):
        return TRAVEL_SPEED if speed == "normal" else PUSH_SPEED

    async def arm_state(self):
        return self.robot.describe_state(await self.robot.arm.state()), []

    async def preview_poses(self, poses):
        requests, labels = [], []
        for index, pose in enumerate(poses[:64]):
            yaws = (
                [math.degrees(y) for y in JAW_YAWS]
                if pose.get("jaw_yaw_deg") is None else [pose["jaw_yaw_deg"]]
            )
            for yaw in yaws:
                requests.append((
                    np.asarray(pose["position_mm"], dtype=float) / 1000,
                    self._orientation(pose["approach"], yaw),
                ))
                labels.append({"pose": index, "jaw_yaw_deg": yaw})
        answers = await self.robot.free_preview(requests)
        return {"previews": [label | answer for label, answer in zip(labels, answers, strict=True)]}, []

    async def move_to(self, position_mm, approach, jaw_yaw_deg, expectation, speed="slow"):
        self._robot_moved()
        report = await self.robot.free_move(
            np.asarray(position_mm, dtype=float) / 1000,
            self._orientation(approach, jaw_yaw_deg),
            self._speed(speed),
            expectation,
        )
        return report, []

    async def move_joints(self, joints_deg, expectation, relative=False, speed="slow"):
        self._robot_moved()
        target = [math.radians(float(value)) for value in joints_deg]
        if relative:
            current = list((await self.robot.arm.state()).measured_joints)
            target = [now + delta for now, delta in zip(current, target, strict=True)]
        return await self.robot.free_joints(target, self._speed(speed), expectation), []

    async def gripper(self, opening, expectation):
        report = await self.robot.grip(float(opening), expectation)
        if report.get("released") and report.get("object_moved_while_held"):
            self.texture_until = len(self.robot.views)
            report["textures"] = (
                "It moved while held, so it may not be exactly where it was. Textures keep "
                "the photos taken up to now and ignore later ones: call write_model now."
            )
        return report, []

    async def drop_views(self, view_ids, reason, object_moved=False):
        self.dropped_views.update(int(v) for v in view_ids)
        report = {"dropped_views": sorted(self.dropped_views), "reason": reason}
        if self.robot.held is not None:
            # A slip breaks the object-follows-gripper assumption from here on.
            self.robot.held = None
            report["holding"] = (
                "No longer tracking a held object. If the jaws still hold it, open and close "
                "them again where it rests to start tracking from there."
            )
        if object_moved:
            self.fresh_from = len(self.robot.views)
            self.texture_until = None
            report["survey"] = (
                "Starting a fresh survey: textures use only photos taken from now on, so "
                "photograph the object again where it now rests."
            )
        return report, []

    async def go_ready(self):
        self._robot_moved()
        await self.robot.go_ready()
        return self.robot.describe_state(await self.robot.arm.state()), []

    def _robot_moved(self) -> None:
        self.robot._hover = None

    def _refuse_while_holding(self, tool: str) -> None:
        if self.robot.held is not None:
            raise MotionRefused(
                f"{tool} is refused while holding the object; put it back and open the "
                "gripper first, or use move_to / move_joints / capture_scene_cameras"
            )

    async def capture_scene_cameras(self):
        names = [
            name
            for name in await self.robot.station.camera_names()
            if name != self.robot.wrist_camera
        ]
        images, calibrated, uncalibrated = [], [], []
        for name in names:
            camera = fixed_camera.load(name)
            if camera is None:
                frame = await self.robot.station.camera_jpeg(name)
                images.append((f"fixed camera {name} (uncalibrated)", frame.jpeg))
                uncalibrated.append(name)
                continue
            view = await self.robot.capture_fixed(camera, f"fixed {name}")
            images.append((f"view {view.id}: fixed {name}", Path(view.image).read_bytes()))
            calibrated.append(view.summary())
        return {"calibrated_views": calibrated, "uncalibrated_cameras": uncalibrated}, images

    async def poke(self, contact_mm, direction, depth_mm, label):
        self._refuse_while_holding("poke")
        depth = min(max(float(depth_mm), 3.0), 30.0) / 1000
        poke = await self.robot.poke(
            np.asarray(contact_mm, dtype=float) / 1000,
            np.asarray(direction, dtype=float),
            depth,
            label,
        )
        by_id = {view.id: view for view in self.robot.views}
        images = [
            (f"poke {poke.id} {phase} (view {view_id})", Path(by_id[view_id].image).read_bytes())
            for phase, view_id in poke.views.items()
        ]
        summary = poke.summary()
        if (summary.get("scene_change_percent") or 0.0) > MOVED_SCENE_CHANGE_PERCENT:
            # The poke slid the object: earlier photos no longer match where it is.
            self.fresh_from = len(self.robot.views)
            summary["object_moved"] = (
                "The object moved. Photos taken before this poke are no longer used for "
                "textures: take the overhead and side views again before write_model."
            )
        return summary, images

    async def write_model(self, mjcf_text, compare_view_ids=None, blender_script=None):
        if blender_script:
            self.parts_builds += 1
            try:
                self.parts = await asyncio.to_thread(
                    parts.build,
                    blender_script,
                    self.model_directory / "parts" / f"build{self.parts_builds}",
                    self.model_directory / "parts" / "collision_cache",
                )
            except parts.PartsError as error:
                return {"blender_error": str(error)[-2000:]}, []
        self.model_versions += 1
        source_path = self.model_directory / f"object_v{self.model_versions}_source.xml"
        source_path.write_text(mjcf_text)
        version_path = self.model_directory / f"object_v{self.model_versions}.xml"
        survey = [view.id for view in self.robot.views if ":" not in view.label]
        view_ids = [int(v) for v in compare_view_ids] if compare_view_ids else survey[-4:]
        by_id = {view.id: view for view in self.robot.views}
        # WHY: Comparing a few views must not hide the rest from the texture: the
        # overhead photo is often the only one that shows a top face. Photos from before
        # the object last moved show it somewhere else, so they are left out.
        until = self.texture_until if self.texture_until is not None else len(by_id)
        texture_views = [
            by_id[v] for v in survey
            if self.fresh_from <= v < until and v not in self.dropped_views
        ] or [
            by_id[v] for v in view_ids
        ]
        parts_summary = self.parts.summary() if self.parts else {}
        try:
            mjcf.assemble(source_path, self.parts, version_path)
            if self.parts:
                textures = await asyncio.to_thread(
                    texture.bake, version_path, self.parts, texture_views, self.fovy,
                    self.model_directory / "textures" / f"v{self.model_versions}",
                )
                texture.apply(version_path, textures)
                for name, textured in textures.items():
                    parts_summary["parts"][name] |= textured.summary()
            report, composites = mjcf.compare_views(
                version_path, self.robot.views, view_ids, self.fovy
            )
        except mjcf.ModelError as error:
            return {"version": self.model_versions, "error": str(error), **parts_summary}, []
        latest = self.model_directory / "object.xml"
        shutil.copyfile(version_path, latest)
        self.model_path = latest
        self.coverage = {
            name: part["surface_seen_percent"]
            for name, part in parts_summary.get("parts", {}).items()
            if "surface_seen_percent" in part
        }
        return {"version": self.model_versions, **report.summary(), **parts_summary}, [
            (f"REAL | MODEL view {view_id}", image) for view_id, image in composites.items()
        ]

    async def replay_poke(self, poke_id):
        if self.model_path is None:
            return {"error": "write_model first"}, []
        poke = self.robot.pokes[int(poke_id)]
        result, images = mjcf.replay_poke(self.model_path, self.robot.views, poke, self.fovy)
        return result | {"real": poke.summary()}, [
            (f"poke {poke.id} {phase}: REAL | MODEL", image) for phase, image in images.items()
        ]

    async def finish(self, report):
        unseen = {
            name: seen for name, seen in self.coverage.items() if seen < self.min_coverage
        }
        if unseen and self.finish_refusals < MAX_FINISH_REFUSALS:
            self.finish_refusals += 1
            return {
                "error": "not finished: these parts have surfaces no photo saw",
                "surface_seen_percent": unseen,
                "required_percent": self.min_coverage,
                "how": "Take the views that show the missing faces, then write_model "
                "again: capture_view at elevation 85 for top faces; orbit_view at "
                "azimuths 0, 60, 120, 180 and -150 for the sides; pick_and_show with "
                "show_underside true for the bottom and the far sides. Say in the "
                "report which faces stay unseen and why if a view is refused.",
                "refusals_left": MAX_FINISH_REFUSALS - self.finish_refusals,
            }, []
        self.report = report
        return {"finished": True, "model": str(self.model_path)}, []

    # ----- loop --------------------------------------------------------------------
    def _declarations(self) -> list[types.Tool]:
        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=name, description=description, parameters_json_schema=schema
                    )
                    for name, description, schema in TOOL_SPECS
                ]
            )
        ]

    async def _dispatch(self, name: str, arguments: dict):
        if name == "write_model":
            arguments = {"mjcf_text": arguments.get("mjcf", ""), **{k: v for k, v in arguments.items() if k != "mjcf"}}
        handler = getattr(self, name, None) if name in {spec[0] for spec in TOOL_SPECS} else None
        if handler is None:
            return {"error": f"unknown tool {name}"}, []
        try:
            return await handler(**arguments)
        except MotionRefused as refusal:
            return {"error": f"motion refused: {refusal}"}, []
        except (TypeError, ValueError, IndexError, KeyError) as error:
            return {"error": f"{type(error).__name__}: {error}"}, []

    def _prune_images(self, history: list[types.Content]) -> None:
        image_messages = [
            content
            for content in history
            if content.role == "user"
            and any(part.inline_data for part in content.parts or [])
        ]
        for content in image_messages[:-KEEP_IMAGE_MESSAGES]:
            content.parts = [
                part if not part.inline_data else types.Part.from_text(text="[older image omitted]")
                for part in content.parts
            ]

    def _write_log(self, text: str) -> None:
        print(text, flush=True)
        self.log.write(text + "\n")
        self.log.flush()

    async def _execute_calls(
        self, turn: int, calls: list[tuple[str | None, str, dict]]
    ) -> list[tuple[str | None, str, dict, list[tuple[str, bytes]]]]:
        """Run each (call_id, name, arguments) and log it; provider-neutral."""
        executed = []
        for call_id, name, arguments in calls:
            shown = {
                k: (f"<{len(v)} chars>" if k in LONG_ARGUMENTS else v)
                for k, v in arguments.items()
            }
            self._write_log(f"[turn {turn}] -> {name} {json.dumps(shown)}")
            result, images = await self._dispatch(name, arguments)
            self._write_log(f"[turn {turn}] <- {json.dumps(result)[:600]}")
            executed.append((call_id, name, result, images))
        return executed

    async def run(self, task: str, max_turns: int) -> str | None:
        loop = self._run_gemini if self.provider == "gemini" else self._run_openai
        report = await loop(task, max_turns)
        if self.report is not None:
            self._write_log(f"\nREPORT\n{self.report}")
        elif report is None:
            self._write_log("Stopped without a report.")
        return self.report

    async def _run_gemini(self, task: str, max_turns: int) -> str | None:
        config = types.GenerateContentConfig(
            system_instruction=self._instructions(),
            tools=self._declarations(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        history: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=task)])
        ]
        nudged = False
        async with genai.Client().aio as client:
            for turn in range(1, max_turns + 1):
                self._prune_images(history)
                response = await client.models.generate_content(
                    model=self.model_name, contents=history, config=config
                )
                if not response.candidates or response.candidates[0].content is None:
                    self._write_log(f"[turn {turn}] empty response: {response.prompt_feedback}")
                    return None
                content = response.candidates[0].content
                # CONSTRAINT: keep the model's content intact; thought signatures ride on parts.
                history.append(content)
                for part in content.parts or []:
                    if part.text and not part.thought:
                        self._write_log(f"\n[turn {turn}] gemini: {part.text.strip()}")
                calls = [
                    (part.function_call.id, part.function_call.name, dict(part.function_call.args or {}))
                    for part in content.parts or []
                    if part.function_call
                ]
                if not calls:
                    if nudged:
                        return self.report
                    nudged = True
                    history.append(types.Content(role="user", parts=[types.Part.from_text(text=NUDGE)]))
                    continue
                responses, image_parts = [], []
                for call_id, name, result, images in await self._execute_calls(turn, calls):
                    key = "error" if "error" in result else "result"
                    responses.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call_id, name=name, response={key: result}
                            )
                        )
                    )
                    for caption, data in images:
                        image_parts.append(types.Part.from_text(text=caption))
                        image_parts.append(types.Part.from_bytes(data=data, mime_type=_mime(data)))
                history.append(types.Content(role="user", parts=responses))
                if image_parts:
                    history.append(types.Content(role="user", parts=image_parts))
                if self.report is not None:
                    return self.report
        self._write_log("Reached the turn limit.")
        return self.report

    async def _run_openai(self, task: str, max_turns: int) -> str | None:
        from openai import AsyncOpenAI

        tools = [
            {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": schema,
                "strict": False,
            }
            for name, description, schema in TOOL_SPECS
        ]
        pending: list[dict] = [
            {"role": "user", "content": [{"type": "input_text", "text": task}]}
        ]
        previous_id: str | None = None
        nudged = False
        async with AsyncOpenAI() as client:
            for turn in range(1, max_turns + 1):
                # WHY: stored responses keep history (and earlier images) server-side;
                # truncation="auto" drops the oldest turns if the context fills up.
                response = await client.responses.create(
                    model=self.model_name,
                    instructions=self._instructions(),
                    tools=tools,
                    input=pending,
                    store=True,
                    truncation="auto",
                    **({"previous_response_id": previous_id} if previous_id else {}),
                )
                previous_id = response.id
                if response.status != "completed":
                    self._write_log(
                        f"[turn {turn}] response {response.status}: {response.incomplete_details or response.error}"
                    )
                    return None
                if response.output_text:
                    self._write_log(f"\n[turn {turn}] openai: {response.output_text.strip()}")
                calls = []
                for item in response.output:
                    if item.type != "function_call":
                        continue
                    try:
                        arguments = json.loads(item.arguments or "{}")
                    except json.JSONDecodeError as error:
                        arguments = {"__invalid_json__": str(error)}
                    calls.append((item.call_id, item.name, arguments))
                if not calls:
                    if nudged:
                        return self.report
                    nudged = True
                    pending = [{"role": "user", "content": [{"type": "input_text", "text": NUDGE}]}]
                    continue
                pending = []
                image_messages = []
                for call_id, name, result, images in await self._execute_calls(turn, calls):
                    key = "error" if "error" in result else "result"
                    pending.append(
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": json.dumps({key: result}),
                        }
                    )
                    if images:
                        content = [{"type": "input_text", "text": f"Images from tool call {call_id} ({name})."}]
                        for caption, data in images:
                            content.append({"type": "input_text", "text": caption})
                            content.append(
                                {
                                    "type": "input_image",
                                    "image_url": f"data:{_mime(data)};base64,"
                                    + base64.standard_b64encode(data).decode("ascii"),
                                    "detail": "auto",
                                }
                            )
                        image_messages.append({"role": "user", "content": content})
                # CONSTRAINT: every function_call_output must come before other input items.
                pending.extend(image_messages)
                if self.report is not None:
                    return self.report
        self._write_log("Reached the turn limit.")
        return self.report


def _mime(data: bytes) -> str:
    return "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
