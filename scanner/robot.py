"""Arm actions the agent uses: aim the wrist camera, capture, poke and rehome.

Everything goes through the RUA SDK under one control lease, so the station's joint
limits, surface guard and protective stops apply to every motion.
"""

import asyncio
import io
import json
import math
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    ArmMode,
    GraspOrientation,
    PosePreviewCandidate,
    PreviewPose,
    PreviewProjected,
    ProjectedPose,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.station_client import (
    JointSpeedRadiansPerSecond,
    Lease,
    WorldPositionMeters,
)
from PIL import Image, ImageFilter

from scanner.geometry import (
    camera_pose_from_tool,
    camera_view_axis,
    matrix_to_quaternion,
    mm,
    quaternion_to_matrix,
    unit,
    viewing_direction,
    xyzw_to_wxyz,
)

TRAVEL_SPEED = JointSpeedRadiansPerSecond(0.8)
PUSH_SPEED = JointSpeedRadiansPerSecond(0.25)
MINIMUM_TOOL_HEIGHT = 0.02  # metres above the tabletop for camera viewpoints
POKE_STANDOFF = 0.04  # metres back from the contact point before pushing
# Accept a projected pose this close to the request even if not "within tolerance".
ACCEPT_POSITION_ERROR = 0.008
ACCEPT_ORIENTATION_ERROR = math.radians(12)
CAMERA_SETTLE_SECONDS = 0.4
# A photo must show the camera at rest where the joints say it is: a frame grabbed while
# the arm still moves puts the object somewhere else in the picture than the recorded
# pose predicts, which skews REAL | MODEL comparisons and paints textures off target.
STEADY_FRAME_PERCENT = 0.5  # scene change between consecutive frames that counts as still
STEADY_FRAME_POLL_SECONDS = 0.15
STEADY_FRAME_TIMEOUT_SECONDS = 3.0
TOOL_STANDOFFS = (0.05, 0.065, 0.08, 0.095, 0.11)  # fingertips to target, metres
JAW_YAWS = tuple(k * math.pi / 2 for k in range(4))
PREVIEW_BATCH = 64
MAX_AIM_ERROR_DEGREES = 20.0
# shoulder_pan, shoulder_lift, elbow_flex, wrist_flex (rad): gripper ~25 cm up, over the base
READY_JOINTS = (0.0, -1.7, 1.3, 0.0)
TRIP_OUTCOMES = {"tripped", "faulted", "interrupted", "timed_out"}
RECOVERY_TIMEOUT_SECONDS = 15.0
# Orbit views: gripper straight down over the object. The camera sits 64 mm off the gripper
# axis and tilts 25° in, so its ray crosses the axis this far beyond the fingertips, and
# rolling the wrist swings it around that point at ~65° elevation and ~150 mm range.
ORBIT_CONVERGENCE = 0.043
# The SO-101 points straight down only with the fingertips at most ~73 mm up (60 mm at
# 280 mm out); higher is better, so the jaws block less of the object.
ORBIT_TOOL_HEIGHTS = (0.08, 0.075, 0.07, 0.065, 0.06, 0.055, 0.05)
ORBIT_CLEARANCE = 0.012  # fingertips above the object's top
ORBIT_GRIPPER_OPENING = 1.0  # open: the moving jaw swings out of the camera view
ORBIT_YAWS = tuple(math.radians(degrees) for degrees in range(-180, 180, 5))
MAX_AZIMUTH_ERROR_DEGREES = 15.0
TOP_DOWN = ApproachDirection([0.0, 0.0, -1.0])
# Pick and show: a top-down grasp with the jaws closing across the line from the base
# (world Y on the centre line; wrist roll near +1.6 rad, leaving ~250° of roll to turn the
# object one way). The fingers slide in from the base side, so the object may stand above
# the fingertips by up to FINGER_LENGTH; the gripper only points straight down with its
# fingertips up to ~73 mm high, which caps the grasp height.
GRASP_YAW = -math.pi / 2
# The tool point is where the jaws meet when closed: the fixed jaw's inner face. That jaw
# stays put and the swinging one pushes the object against it, so the tool point goes
# beside the object on the fixed-jaw side (to the arm's right, -Y on the centre line).
GRASP_CLEARANCE = 0.004
MAXIMUM_GRASP_WIDTH = 0.07
GRIP_DEPTH = 0.032  # fingertips this far below the object's top
FINGER_LENGTH = 0.035
SLIDE_IN = 0.07
# WHY: a tall object held near its top tilts and slips down in the soft jaws when lifted
# far, then jams into the table and tips over when lowered. Barely lifting it keeps it
# upright and lets it turn with the table still steadying it.
LIFTS = (0.004, 0.002)
# A soft object held by one narrow part (a plush's limb or head) hangs from it: lift it
# clear of the mat so the rest does not drag while the wrist turns, and let it stop swaying.
PART_LIFTS = (0.07, 0.05, 0.035, 0.02)
PART_SETTLE_SECONDS = 2.0
MINIMUM_GRIP_HEIGHT = 0.012
HELD_MINIMUM_OPENING = 0.03  # gripper opening after closing; below this it missed
WRIST_ROLL_LIMITS = (-2.69, 2.79)  # radians, with a little margin inside the joint range
SHOW_SETTLE_SECONDS = 0.8
RELEASE_EXTRA_OPENING = 0.25  # open this much past the held opening to let go
# Underside view: tool heights and distances from the base (metres) to try, with the
# fingers pointing at the fixed camera so it sees the face that rested on the table.
UNDERSIDE_HEIGHTS = (0.14, 0.11, 0.17)
# Side grasp, for objects too tall to grip from above: fingers horizontal, pointing away
# from the base, jaws closing sideways, at about half the object's height. Turning the wrist
# would only spin the object about the line to a camera in front of the arm, so instead the
# held object is tipped so each unseen face (bottom, flanks, back) points at the camera.
SIDE_GRIP_FRACTION = 0.55
PAN_AXIS_XY = np.array([0.0388, 0.0])  # shoulder_pan axis; approaches lie in planes through it
SIDE_HEIGHT_STEPS = (0.0, 0.01, -0.01, 0.02, -0.02, 0.03, -0.03)
SIDE_LIFTS = (0.04, 0.03, 0.02)
SIDE_FINGER_INSET = 0.005  # keep the palm this far off the near face
SIDE_FACE_MAX_DEGREES = 55.0
PRESENT_REACHES = (0.18, 0.22, 0.26)
PRESENT_HEIGHTS = (0.12, 0.15, 0.18, 0.21)
PRESENT_ELEVATIONS_DEG = (-60, -30, 0, 30, 60)
PRESENT_HEADINGS_DEG = (-90, -45, 0, 45, 90)
UNDERSIDE_REACHES = (0.22, 0.26, 0.18)


RETRY_PAUSE_SECONDS = 1.0


def _suspect_temperature_reading(result) -> bool:
    detail = str(result.detail or "")
    return "over temperature" in detail and "corrupted bus read" in detail


class MotionRefused(Exception):
    """The station could not reach or would not run a requested motion."""


CHANGE_PIXEL_THRESHOLD = 30  # grey levels; above camera noise and small exposure drift


def scene_change_percent(before: str | bytes, after: str | bytes) -> float:
    """Percent of a blurred, downscaled image pair that changed by more than the threshold."""
    def load(source: str | bytes) -> np.ndarray:
        image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source).convert("L").resize((160, 120)).filter(ImageFilter.GaussianBlur(1.5))
        return np.asarray(image, dtype=np.int16)

    changed = np.abs(load(before) - load(after)) > CHANGE_PIXEL_THRESHOLD
    return round(float(changed.mean() * 100), 1)


def _spans(azimuths: list[float], gap: float = 12.0) -> str:
    """Sorted angles in degrees as contiguous ranges, e.g. "-180..-123, -63..175"."""
    if not azimuths:
        return "none"
    spans = [[azimuths[0], azimuths[0]]]
    for value in azimuths[1:]:
        if value - spans[-1][1] <= gap:
            spans[-1][1] = value
        else:
            spans.append([value, value])
    return ", ".join(f"{low:.0f}..{high:.0f}" for low, high in spans)


@dataclass
class View:
    id: int
    label: str
    image: str  # path to the wrist JPEG
    camera_position: list[float]
    camera_quaternion_wxyz: list[float]
    tool_position: list[float]
    tool_quaternion_xyzw: list[float]
    joints: list[float]
    request: dict = field(default_factory=dict)
    camera: str | None = None  # None: the wrist camera; else a calibrated fixed camera
    fovy: float | None = None  # degrees; None: the scan's wrist camera field of view
    # 0 closed .. 1 open when the photo was taken; None in runs recorded before it was kept.
    gripper_opening: float | None = None

    def summary(self) -> dict:
        axis = camera_view_axis(np.array(self.camera_quaternion_wxyz))
        return {
            "view_id": self.id,
            "label": self.label,
            **({"fixed_camera": self.camera} if self.camera else {}),
            "camera_position_mm": mm(self.camera_position),
            "camera_looks_along": [round(float(value), 3) for value in axis],
        }


@dataclass
class Poke:
    id: int
    label: str
    contact_mm: list[float]
    direction: list[float]
    depth_mm: float
    start_mm: list[float]
    commanded_end_mm: list[float]
    achieved_end_mm: list[float]
    outcome: str
    detail: str | None
    shortfall_mm: float
    peak_efforts: list[float]
    views: dict[str, int]  # phase -> view id ("before", "pressed", "after")
    orientation_xyzw: list[float] = field(default_factory=list)
    # Share of the picture that differs between the before and after photos, taken from
    # the same arm pose: near 0 when everything returned; large when the object slid or
    # tipped, or a part stayed where the poke left it.
    scene_change_percent: float | None = None

    def summary(self) -> dict:
        data = asdict(self)
        data.pop("orientation_xyzw")
        data["poke_id"] = data.pop("id")
        return data


class ScannerRobot:
    def __init__(
        self,
        station: StationClient,
        lease: Lease,
        arm: str,
        wrist_camera: str,
        run_directory: Path,
        *,
        auto_approve_recovery: bool = False,
    ) -> None:
        self.station = station
        self.lease = lease
        self.arm_name = arm
        self.wrist_camera = wrist_camera
        self.run_directory = run_directory
        self.auto_approve_recovery = auto_approve_recovery
        (run_directory / "views").mkdir(parents=True, exist_ok=True)
        self.views: list[View] = []
        self.pokes: list[Poke] = []
        self._at_ready = False
        self._hover: tuple[np.ndarray, GraspOrientation] | None = None
        # Optional scanner.supervision.FastSupervisor: a fast model that watches the
        # grasp, turn and put-back moves and stops the arm when the scene is off.
        self.supervisor = None
        # Free manipulation: set while the jaws hold the object after grip(). The object
        # moves rigidly with the tool, so fixed-camera photos become views of it in its
        # original place (see capture_fixed).
        self.held: dict | None = None

    @asynccontextmanager
    async def _watched(self, phase: str, expectation: str):
        if self.supervisor is None:
            yield
            return
        async with self.supervisor.watching(phase, expectation):
            yield

    @property
    def arm(self):
        return self.station.arm(self.arm_name)

    @property
    def moving(self):
        return self.lease.arm(self.arm_name)

    async def ensure_enabled(self) -> None:
        if (await self.arm.state()).mode != ArmMode.holding:
            result = await self.arm.enable()
            if not result.completed:
                raise SystemExit(f"Could not enable the arm: {result}")

    async def steady_frame(self, camera: str) -> bytes:
        """A frame the camera took after the arm stopped, once consecutive frames agree."""
        stopped_ns = time.time_ns()
        await asyncio.sleep(CAMERA_SETTLE_SECONDS)
        deadline = time.monotonic() + STEADY_FRAME_TIMEOUT_SECONDS
        previous: bytes | None = None
        while True:
            frame = await self.station.camera_jpeg(camera)
            fresh = frame.captured_at_unix_ns is None or frame.captured_at_unix_ns >= stopped_ns
            if fresh and previous is not None and (
                scene_change_percent(previous, frame.jpeg) <= STEADY_FRAME_PERCENT
            ):
                return frame.jpeg
            if time.monotonic() > deadline:
                return frame.jpeg
            previous = frame.jpeg if fresh else None
            await asyncio.sleep(STEADY_FRAME_POLL_SECONDS)

    async def capture(self, label: str, request: dict | None = None) -> View:
        jpeg = await self.steady_frame(self.wrist_camera)
        state = await self.arm.state()
        if state.tool is None:
            raise MotionRefused("The arm has no tool pose yet; is it enabled?")
        view_id = len(self.views)
        path = self.run_directory / "views" / f"{view_id:03d}.jpg"
        path.write_bytes(jpeg)
        camera_position, camera_quaternion = camera_pose_from_tool(
            state.tool.position, state.tool.quaternion
        )
        view = View(
            id=view_id,
            label=label,
            image=str(path),
            camera_position=camera_position.tolist(),
            camera_quaternion_wxyz=camera_quaternion.tolist(),
            tool_position=list(state.tool.position),
            tool_quaternion_xyzw=list(state.tool.quaternion),
            joints=list(state.measured_joints or []),
            gripper_opening=state.gripper_opening,
            request=request or {},
        )
        self.views.append(view)
        self._save_index()
        return view

    async def capture_fixed(self, camera, label: str) -> View:
        """A photo from a calibrated fixed camera, recorded as a view with its known pose.
        While the object is held, the camera pose is mapped back by the object's motion."""
        state = await self.arm.state()
        if self.held is not None and state.tool is not None:
            await asyncio.sleep(SHOW_SETTLE_SECONDS)
            state = await self.arm.state()
            frame = await self.station.camera_jpeg(camera.name)
            rotation = (
                quaternion_to_matrix(xyzw_to_wxyz(state.tool.quaternion)) @ self.held["rotation"].T
            )
            translation = np.asarray(state.tool.position) - rotation @ self.held["position"]
            camera_rotation = quaternion_to_matrix(np.asarray(camera.quaternion_wxyz))
            return self._record_view(
                frame.jpeg,
                f"{label} held",
                position=rotation.T @ (np.asarray(camera.position) - translation),
                quaternion=matrix_to_quaternion(rotation.T @ camera_rotation),
                state=state,
                request={"held": True, "calibration_rms_px": camera.rms_error_pixels},
                camera=camera.name,
                fovy=camera.fovy,
            )
        frame = await self.station.camera_jpeg(camera.name)
        view_id = len(self.views)
        path = self.run_directory / "views" / f"{view_id:03d}.jpg"
        path.write_bytes(frame.jpeg)
        view = View(
            id=view_id,
            label=label,
            image=str(path),
            camera_position=list(camera.position),
            camera_quaternion_wxyz=list(camera.quaternion_wxyz),
            tool_position=list(state.tool.position) if state.tool else [],
            tool_quaternion_xyzw=list(state.tool.quaternion) if state.tool else [],
            joints=list(state.measured_joints or []),
            gripper_opening=state.gripper_opening,
            request={"calibration_rms_px": camera.rms_error_pixels},
            camera=camera.name,
            fovy=camera.fovy,
        )
        self.views.append(view)
        self._save_index()
        return view

    # ---- Free manipulation: moves the agent composes itself ---------------------------

    def describe_state(self, state) -> dict:
        tool = state.tool
        report = {
            "joints_deg": [round(math.degrees(j), 1) for j in state.measured_joints or []],
            "gripper_opening": round(float(state.gripper_opening or 0.0), 3),
            "efforts": list(state.measured_joint_efforts or []),
            "holding_object": self.held is not None,
        }
        if tool is not None:
            rotation = quaternion_to_matrix(xyzw_to_wxyz(tool.quaternion))
            report |= {
                "tool_mm": mm(np.asarray(tool.position)),
                "approach": np.round(rotation[:, 2], 3).tolist(),
                "jaw_closing_axis": np.round(rotation[:, 0], 3).tolist(),
            }
        return report

    async def free_preview(self, requests: list[tuple[np.ndarray, GraspOrientation]]) -> list:
        answers = []
        for (position, _orientation), pose in zip(
            requests, await self._preview_batch(requests), strict=True
        ):
            if pose is None:
                answers.append({"reachable": False})
                continue
            rotation = quaternion_to_matrix(xyzw_to_wxyz(pose.quaternion))
            answers.append({
                "reachable": True,
                "position_error_mm": round(pose.position_error_meters * 1000, 1),
                "orientation_error_deg": round(math.degrees(pose.orientation_error_radians), 1),
                "joints_deg": [round(math.degrees(j), 1) for j in pose.joints],
                "approach": np.round(rotation[:, 2], 3).tolist(),
                "jaw_closing_axis": np.round(rotation[:, 0], 3).tolist(),
            })
        return answers

    async def _finish_free_move(self, result) -> dict:
        state = await self.arm.state()
        if self.held is not None:
            self.held["moved"] = True
        return {
            "outcome": str(result.outcome),
            "detail": result.detail,
            "completed": bool(result.completed),
        } | self.describe_state(state)

    async def free_move(
        self, position: np.ndarray, orientation: GraspOrientation, speed: float, expectation: str
    ) -> dict:
        async with self._watched("contact" if self.held else "approach", expectation):
            result = await self._move(position, orientation, speed)
        return await self._finish_free_move(result)

    async def free_joints(self, joints: list[float], speed: float, expectation: str) -> dict:
        async with self._watched("contact" if self.held else "approach", expectation):
            result = await self._move_joints(joints, speed)
        return await self._finish_free_move(result)

    async def grip(self, opening: float, expectation: str) -> dict:
        """Set the jaws. Closing on something starts holding it; opening lets go."""
        before = await self.arm.state()
        async with self._watched("contact" if self.held else "approach", expectation):
            await self.moving.set_gripper(float(np.clip(opening, 0.0, 1.0)))
        state = await self.arm.state()
        now = float(state.gripper_opening or 0.0)
        report: dict = {}
        if self.held is None and now < float(before.gripper_opening or 0.0) and (
            opening <= 0.3 and now >= HELD_MINIMUM_OPENING and state.tool is not None
        ):
            self.held = {
                "rotation": quaternion_to_matrix(xyzw_to_wxyz(state.tool.quaternion)),
                "position": np.asarray(state.tool.position),
                "opening": now,
                "moved": False,
            }
            report["grasped"] = (
                "Holding the object. Fixed-camera photos from now on are views of it in its "
                "original place, as long as it does not slip."
            )
        elif self.held is not None and now > self.held["opening"] + 0.02:
            report["released"] = True
            report["object_moved_while_held"] = self.held["moved"]
            self.held = None
        elif opening <= 0.3 and now < HELD_MINIMUM_OPENING:
            report["closed_on_nothing"] = True
        return report | self.describe_state(state)

    async def _preview_batch(
        self, requests: list[tuple[np.ndarray, GraspOrientation]]
    ) -> list[ProjectedPose | None]:
        """Preview many poses in few round trips; None where not reachable closely enough."""
        answers: list[ProjectedPose | None] = []
        for start in range(0, len(requests), PREVIEW_BATCH):
            chunk = requests[start : start + PREVIEW_BATCH]
            candidates = [
                PosePreviewCandidate(
                    id=str(uuid.uuid4()),
                    pose=PreviewPose(position=position.tolist(), orientation=orientation),
                )
                for position, orientation in chunk
            ]
            response = await self.arm.preview_poses(candidates)
            for result in response.results:
                answer = result.answer
                pose = None
                if isinstance(answer, PreviewProjected) and isinstance(
                    answer.projection.outcome, ProjectedPoseOutcome
                ):
                    outcome = answer.projection.outcome
                    if outcome.within_tolerance or (
                        outcome.pose.position_error_meters <= ACCEPT_POSITION_ERROR
                        and outcome.pose.orientation_error_radians
                        <= ACCEPT_ORIENTATION_ERROR
                    ):
                        pose = outcome.pose
                answers.append(pose)
        return answers

    async def _move(self, position: np.ndarray, orientation, speed) -> object:
        return await self._with_retry(lambda: self.moving.move_to_pose(
            WorldPositionMeters(position.tolist()), orientation, max_joint_speed=speed
        ))

    async def _move_joints(self, joints: list[float], speed) -> object:
        return await self._with_retry(
            lambda: self.moving.move_to_joints(joints, max_joint_speed=speed)
        )

    async def _with_retry(self, command) -> object:
        """Run a move; after a trip, recover. A trip the station itself suspects is a bad
        temperature reading is retried once from where the arm stopped."""
        result = await command()
        self._at_ready = False
        if str(result.outcome) in TRIP_OUTCOMES:
            await self._recover(f"{result.outcome}: {result.detail}")
            if _suspect_temperature_reading(result):
                # WHY: motors 4 and 5 each jumped straight from normal to 73-150 C in one
                # cycle on 2026-11-29 and the arm was fine right after; the station's own
                # detail calls this "two corrupted bus reads".
                print("retrying once: the trip looks like a corrupted temperature read", flush=True)
                await asyncio.sleep(RETRY_PAUSE_SECONDS)
                result = await command()
                if str(result.outcome) in TRIP_OUTCOMES:
                    await self._recover(f"{result.outcome}: {result.detail}")
        return result

    async def _confirm(self, message: str) -> None:
        if self.auto_approve_recovery:
            print(f"[sim] {message}", flush=True)
            return
        print(f"\n{message}\nPress Enter to continue (Ctrl-C to abort).", flush=True)
        await asyncio.to_thread(input)

    async def _recover(self, reason: str) -> None:
        """A motion ended early, usually because the arm touched the object.

        WHY: a trip does not always fence the arm. Often it just brakes to a hold, and
        approve_recovery is then refused as arm_busy. Act on what the state shows."""
        print(f"\nThe arm stopped: {reason}", flush=True)
        deadline = asyncio.get_running_loop().time() + RECOVERY_TIMEOUT_SECONDS
        while asyncio.get_running_loop().time() < deadline:
            state = await self.arm.state()
            awaiting_approval = any(
                interlock.kind == "recovery_approval_required"
                for interlock in state.interlocks
            )
            if awaiting_approval:
                await self._confirm(
                    "The arm needs recovery approval. Check the arm and object and "
                    "support the arm."
                )
                result = await self.arm.approve_recovery()
                if not result.completed:
                    print(f"approve_recovery: {result.outcome}: {result.detail}", flush=True)
            elif state.mode == ArmMode.faulted:
                await self._confirm(f"The arm faulted ({state.fault}); it will be re-enabled.")
                await self.arm.clear_fault()
                await self.arm.enable()
            elif state.mode == ArmMode.disabled:
                await self._confirm("The arm lost torque; it will be re-enabled.")
                await self.arm.enable()
            elif state.mode == ArmMode.holding:
                self._at_ready = False
                return
            await asyncio.sleep(0.2)
        raise SystemExit(f"The arm did not recover within {RECOVERY_TIMEOUT_SECONDS} s.")

    async def go_ready(self) -> None:
        """Lift to a high joint pose above the base so the next move descends onto the
        object from above instead of sweeping through it; the station knows nothing of
        the object, so collisions with it trip the arm."""
        if self._at_ready:
            return
        self._hover = None
        roll = (await self.arm.state()).measured_joints[4]
        result = await self._move_joints([*READY_JOINTS, roll], TRAVEL_SPEED)
        if not result.completed:
            raise MotionRefused(f"ready move {result.outcome}: {result.detail}")
        self._at_ready = True

    async def look_at(
        self,
        target: np.ndarray,
        elevation_degrees: float,
        heading_offset_degrees: float,
        distance: float,
        label: str,
    ) -> View:
        """Point the wrist camera (not the gripper) at the target.

        The camera sits ~10 cm behind the fingertips and looks ~25° off the gripper axis,
        and the 5-DOF arm reaches only some approaches, so search gripper poses with one
        batched preview and keep the one whose camera aims best at the target.
        """
        wanted_elevation = float(np.clip(elevation_degrees, 5, 90))
        requests, meta = [], []
        for approach_elevation in range(0, 91, 10):
            approach = viewing_direction(target, approach_elevation, heading_offset_degrees)
            for standoff in TOOL_STANDOFFS:
                position = target - standoff * approach
                if position[2] < MINIMUM_TOOL_HEIGHT:
                    continue
                for yaw in JAW_YAWS:
                    orientation = GraspOrientation(
                        approach=ApproachDirection(approach.tolist()), jaw_yaw_radians=yaw
                    )
                    requests.append((position, orientation))
                    meta.append(standoff)
        best = None
        for (position, orientation), standoff, pose in zip(
            requests, meta, await self._preview_batch(requests), strict=True
        ):
            if pose is None:
                continue
            camera_position, camera_quaternion = camera_pose_from_tool(
                pose.position, pose.quaternion
            )
            axis = camera_view_axis(camera_quaternion)
            to_target = target - camera_position
            range_to_target = float(np.linalg.norm(to_target))
            aim_error = math.degrees(math.acos(np.clip(axis @ to_target / range_to_target, -1, 1)))
            elevation = math.degrees(math.asin(np.clip(-to_target[2] / range_to_target, -1, 1)))
            wanted = viewing_direction(target, wanted_elevation, heading_offset_degrees)
            heading_error = (
                abs(math.degrees(math.remainder(
                    math.atan2(to_target[1], to_target[0]) - math.atan2(wanted[1], wanted[0]),
                    math.tau,
                )))
                if elevation < 80
                else 0.0
            )
            score = (
                aim_error
                + 0.5 * abs(elevation - wanted_elevation)
                + 0.5 * heading_error
                + 0.15 * abs(range_to_target - distance) * 1000
                - 50 * standoff  # prefer keeping the fingers further from the object
            )
            if best is None or score < best[0]:
                best = (score, np.asarray(pose.position), orientation, aim_error, elevation)
        if best is None:
            raise MotionRefused("no reachable pose lets the camera see that point")
        _score, position, orientation, aim_error, elevation = best
        if aim_error > MAX_AIM_ERROR_DEGREES:
            raise MotionRefused(
                f"best reachable camera pose misses the target by {aim_error:.0f} deg"
            )
        await self.go_ready()
        result = await self._move(position, orientation, TRAVEL_SPEED)
        if not result.completed:
            raise MotionRefused(f"move {result.outcome}: {result.detail}")
        return await self.capture(
            label,
            {
                "target_mm": mm(target),
                "requested_elevation_deg": wanted_elevation,
                "achieved_elevation_deg": round(elevation, 1),
                "aim_error_deg": round(aim_error, 1),
                "heading_offset_deg": heading_offset_degrees,
            },
        )

    async def orbit_view(
        self, center_xy: np.ndarray, object_top: float, azimuth_degrees: float, label: str
    ) -> View:
        """Look at the object from any side by rolling the wrist over it.

        A 5-DOF arm can only look outward from its base, but with the gripper pointing
        straight down the off-axis camera circles the gripper axis as the wrist rolls. That
        reaches the far side and most of the flanks, at ~65° elevation. Azimuth is where the
        camera sits around the object: 0 = beyond it (+X), 90 = its +Y side, 180 = between
        the base and the object. Only objects up to ~60 mm tall leave room for the fingers.
        """
        heights = [h for h in ORBIT_TOOL_HEIGHTS if h >= object_top + ORBIT_CLEARANCE]
        if not heights:
            raise MotionRefused(
                f"object too tall to orbit: the fingers can point straight down only up to "
                f"{max(ORBIT_TOOL_HEIGHTS) * 1000:.0f} mm, which must clear its top by "
                f"{ORBIT_CLEARANCE * 1000:.0f} mm; use capture_view"
            )
        requests = [
            (
                np.array([center_xy[0], center_xy[1], height]),
                GraspOrientation(approach=TOP_DOWN, jaw_yaw_radians=yaw),
            )
            for height in heights
            for yaw in ORBIT_YAWS
        ]
        candidates = []
        for (position, orientation), pose in zip(
            requests, await self._preview_batch(requests), strict=True
        ):
            # WHY: near the top of its reach the station accepts a pose a few mm lower than
            # asked, so check clearance against where the fingertips will really be.
            if pose is None or pose.position[2] < object_top + ORBIT_CLEARANCE:
                continue
            center = np.asarray(pose.position) - [0.0, 0.0, ORBIT_CONVERGENCE]
            camera_position, camera_quaternion = camera_pose_from_tool(
                pose.position, pose.quaternion
            )
            offset = camera_position - center
            azimuth = math.degrees(math.atan2(offset[1], offset[0]))
            error = abs(math.degrees(math.remainder(math.radians(azimuth - azimuth_degrees), math.tau)))
            aim_error = math.degrees(math.acos(np.clip(
                camera_view_axis(camera_quaternion) @ -offset / np.linalg.norm(offset), -1, 1
            )))
            candidates.append(
                (error, -pose.position[2], azimuth, aim_error, np.asarray(pose.position), orientation, center)
            )
        if not candidates:
            raise MotionRefused(
                "the gripper cannot point straight down over that point with the fingertips "
                f"{ORBIT_CLEARANCE * 1000:.0f} mm above the object's top; use capture_view"
            )
        close = [c for c in candidates if c[0] <= MAX_AZIMUTH_ERROR_DEGREES]
        if not close:
            reachable = sorted({round(c[2]) for c in candidates})
            raise MotionRefused(
                f"camera azimuth {azimuth_degrees:.0f} is out of wrist-roll range here; "
                f"reachable: {_spans(reachable)}"
            )
        # Highest fingertips first, then the closest azimuth.
        _error, _height, azimuth, aim_error, position, orientation, center = min(
            close, key=lambda c: (c[1], c[0])
        )
        if self._hover is None or np.linalg.norm(self._hover[0] - position) > 0.005:
            await self.go_ready()
            await self.moving.set_gripper(ORBIT_GRIPPER_OPENING)
        result = await self._move(position, orientation, TRAVEL_SPEED)
        self._hover = (position, orientation)
        if not result.completed:
            raise MotionRefused(f"orbit move {result.outcome}: {result.detail}")
        return await self.capture(
            label,
            {
                "orbit_center_mm": mm(center),
                "fingertips_height_mm": round(float(position[2]) * 1000, 1),
                "requested_azimuth_deg": azimuth_degrees,
                "achieved_azimuth_deg": round(azimuth, 1),
                "aim_error_deg": round(aim_error, 1),
            },
        )

    async def pick_and_show(
        self, center_xy: np.ndarray, object_top: float, width: float,
        angles_degrees: list[float], cameras: list, label: str,
        *, show_underside: bool = False, grip_part: bool = False, depth: float | None = None,
        side: bool = False,
    ) -> tuple[list[View], dict]:
        """Grasp the object from above, lift it a little, turn it in front of fixed cameras,
        then put it back as it was.

        Each fixed-camera photo is stored as a view of the object in its original place: the
        object moved rigidly with the gripper, so the camera is moved by the inverse of that
        motion. Angles turn the object counterclockwise seen from above.
        """
        if width > MAXIMUM_GRASP_WIDTH:
            raise MotionRefused(f"{width * 1000:.0f} mm is wider than the jaws open")
        radial = unit(np.array([center_xy[0], center_xy[1], 0.0]))
        closing = np.array([-radial[1], radial[0], 0.0])  # fixed jaw -> swinging jaw
        tip_height = max(object_top - GRIP_DEPTH, MINIMUM_GRIP_HEIGHT)
        grasp = (
            np.array([center_xy[0], center_xy[1], tip_height])
            - (width / 2 + GRASP_CLEARANCE) * closing
        )
        start = grasp - SLIDE_IN * radial
        orientation = GraspOrientation(approach=TOP_DOWN, jaw_yaw_radians=GRASP_YAW)
        lifted_options = [grasp + [0.0, 0.0, lift] for lift in (PART_LIFTS if grip_part else LIFTS)]
        settle = PART_SETTLE_SECONDS if grip_part else SHOW_SETTLE_SECONDS
        side = side or object_top - tip_height > FINGER_LENGTH
        sway = (
            " It is soft and held by one part, so the rest of it sags and sways below the "
            "jaws; that is expected. Stop only if it drops or is dragged hard into the table."
            if grip_part else ""
        )
        poses = [None, None] if side else await self._preview_batch(
            [(start, orientation), (grasp, orientation)]
            + [(lifted, orientation) for lifted in lifted_options]
        )
        if poses[0] is None or poses[1] is None:
            # Too tall, or not reachable straight down: grip it from the side instead.
            plan = await self._plan_side_grasp(
                center_xy, object_top, width, depth if depth else width, radial
            )
            if plan is not None:
                side = True
                start, grasp, orientation, lifted_options, lifted_poses = plan
                poses = [True, True, *lifted_poses]
        if poses[0] is None or poses[1] is None:
            raise MotionRefused(
                f"cannot grasp straight down with the fingertips at {tip_height * 1000:.0f} mm "
                "there (the limit is about 73 mm), nor from the side; move the object "
                "18-25 cm from the base"
            )
        lifted = next(
            (option for option, pose in zip(lifted_options, poses[2:], strict=True) if pose),
            grasp,
        )
        reference = (await self.station.camera_jpeg(cameras[0].name)).jpeg if cameras else None
        await self.go_ready()
        await self.moving.set_gripper(1.0)
        async with self._watched(
            "approach",
            (
                f"The open gripper, fingers pointing horizontally away from the arm, moves in "
                f"beside {label} (sliding forward, or coming down from above with the jaws "
                "straddling it) so the object ends up between the fingers. Nothing else is in "
                "the workspace."
                if side else
                f"The open gripper comes straight down beside {label} and slides in so the "
                "object ends up between the two fingertips. Nothing else is in the workspace."
            )
            + (
                f" Only one narrow part of {label} goes between the fingertips; the rest of "
                "the soft object lies right beside the fingers and may be brushed, which is "
                "expected. The wrist camera may show the scene rotated."
                if grip_part else ""
            ),
        ):
            for target, speed, what in ((start, TRAVEL_SPEED, "approach"), (grasp, PUSH_SPEED, "slide in")):
                result = await self._move(target, orientation, speed)
                if not result.completed:
                    raise MotionRefused(f"{what} {result.outcome}: {result.detail}")
            await self.moving.set_gripper(0.0)
        state = await self.arm.state()
        if (state.gripper_opening or 0.0) < HELD_MINIMUM_OPENING:
            await self.moving.set_gripper(1.0)
            await self._move(start, orientation, TRAVEL_SPEED)
            await self.go_ready()
            raise MotionRefused("the gripper closed on nothing; check the object's centre")
        held_opening = float(state.gripper_opening)
        grasp_rotation = quaternion_to_matrix(xyzw_to_wxyz(state.tool.quaternion))
        grasp_position = np.asarray(state.tool.position)
        await self._move(lifted, orientation, PUSH_SPEED)
        grasp_joints = list((await self.arm.state()).measured_joints)
        views: list[View] = []
        skipped = []
        try:
            if side and cameras:
                views.extend(await self._present_faces(
                    cameras, grasp_rotation, grasp_position, lifted, orientation,
                    np.array([center_xy[0], center_xy[1], object_top / 2]),
                    object_top, width, depth if depth else width, label, settle,
                ))
            for angle in [] if side else angles_degrees:
                roll = grasp_joints[4] - math.radians(angle)
                if not WRIST_ROLL_LIMITS[0] <= roll <= WRIST_ROLL_LIMITS[1]:
                    skipped.append(angle)
                    continue
                async with self._watched(
                    "contact",
                    f"{label} stays held between the jaws while the wrist turns it. It "
                    "does not slip, tip or drop, and nothing else is in the workspace." + sway,
                ):
                    turn = await self._move_joints([*grasp_joints[:4], roll], PUSH_SPEED)
                if str(turn.outcome) in TRIP_OUTCOMES:
                    break
                await asyncio.sleep(settle)
                now = await self.arm.state()
                # Object motion since the grasp, M = T_now * T_grasp^-1.
                rotation = quaternion_to_matrix(xyzw_to_wxyz(now.tool.quaternion)) @ grasp_rotation.T
                translation = np.asarray(now.tool.position) - rotation @ grasp_position
                for camera in cameras:
                    frame = await self.station.camera_jpeg(camera.name)
                    camera_rotation = quaternion_to_matrix(np.asarray(camera.quaternion_wxyz))
                    views.append(self._record_view(
                        frame.jpeg,
                        f"{label} turned {angle:.0f} ({camera.name})",
                        position=rotation.T @ (np.asarray(camera.position) - translation),
                        quaternion=matrix_to_quaternion(rotation.T @ camera_rotation),
                        state=now,
                        request={
                            "object_turned_deg": angle,
                            "gripper_opening": round(float(now.gripper_opening or 0.0), 3),
                        },
                        camera=camera.name,
                        fovy=camera.fovy,
                    ))
            if show_underside and cameras and not side:
                underside = await self._show_underside(
                    cameras, grasp_rotation, grasp_position, label, sway=sway, settle=settle
                )
                views.extend(underside)
        finally:
            # Put it back as it was: same roll, same place. WHY: opening wide swings the
            # moving jaw up and out, which drags a tall object over; open just enough to
            # let go, rise clear of it, then slide out.
            await self._move_joints(grasp_joints, PUSH_SPEED)
            await self._move(grasp, orientation, PUSH_SPEED)
            await self.moving.set_gripper(min(1.0, held_opening + RELEASE_EXTRA_OPENING))
            if side:
                # Fingers are horizontal around it: back straight out, do not lift it.
                await self._move(start, orientation, PUSH_SPEED)
            else:
                await self._move(lifted, orientation, PUSH_SPEED)
                await self._move(lifted - SLIDE_IN * radial, orientation, PUSH_SPEED)
            await self.go_ready()
        report = {
            "views": [view.id for view in views],
            "skipped_angles_out_of_wrist_range": skipped,
            "grasp_fingertips_mm": mm(grasp),
            "lifted_mm": round(float(lifted[2] - grasp[2]) * 1000, 1),
            "held_gripper_opening": round(held_opening, 3),
            "grasp": "side" if side else "top",
        }
        if grip_part:
            report["note"] = (
                "Held by one part: the rest sagged, so these views show which features are "
                "on which side but not exact shape or position."
            )
        if reference is not None:
            after = await self.station.camera_jpeg(cameras[0].name)
            report["put_back_scene_change_percent"] = scene_change_percent(reference, after.jpeg)
        return views, report

    async def _plan_side_grasp(
        self, center_xy: np.ndarray, object_top: float, width: float, depth: float,
        radial: np.ndarray,
    ):
        """Fingers horizontal and pointing away from the base, jaws closing sideways, about
        half way up. Returns (start, grasp, orientation, lifted options, lifted poses) or
        None when no such grasp is reachable."""
        middle = SIDE_GRIP_FRACTION * object_top
        heights = []
        for step in SIDE_HEIGHT_STEPS:
            height = float(np.clip(middle + step, MINIMUM_GRIP_HEIGHT + 0.02, object_top - 0.01))
            if all(abs(height - known) > 1e-4 for known in heights):
                heights.append(height)
        # The fingers are FINGER_LENGTH long: on a deep object stop short of its centre so
        # the palm stays off the near face.
        inset = max(0.0, depth / 2 - (FINGER_LENGTH - SIDE_FINGER_INSET))
        approach = ApproachDirection(radial.tolist())
        probes = [
            (np.array([center_xy[0], center_xy[1], height]) - inset * radial,
             GraspOrientation(approach=approach, jaw_yaw_radians=yaw))
            for height in heights for yaw in JAW_YAWS
        ]
        candidates = []
        for (point, orientation), pose in zip(probes, await self._preview_batch(probes), strict=True):
            if pose is None:
                continue
            jaw_axis = quaternion_to_matrix(xyzw_to_wxyz(pose.quaternion))[:, 0]
            if abs(jaw_axis[2]) > 0.3:
                continue  # jaws would close vertically
            # WHY: previews show the fixed jaw -> swinging jaw direction is the tool's -X.
            closing = -unit(np.array([jaw_axis[0], jaw_axis[1], 0.0]))
            grasp = point - (width / 2 + GRASP_CLEARANCE) * closing
            # WHY: a 5-DOF arm can only point within the vertical plane through the pan axis
            # and the tool point, so aim along that plane at the shifted grasp point.
            heading = unit(np.array([*(grasp[:2] - PAN_AXIS_XY), 0.0]))
            orientation = GraspOrientation(
                approach=ApproachDirection(heading.tolist()),
                jaw_yaw_radians=orientation.jaw_yaw_radians,
            )
            # Slide in level from the base side, or (WHY: the fingers cannot point level that
            # close to the base) drop in from above with the open jaws straddling it.
            above = grasp + [0.0, 0.0, max(object_top - grasp[2] + 0.03, 0.05)]
            for start in (grasp - SLIDE_IN * heading, above):
                candidates.append((start, grasp, orientation))
        for start, grasp, orientation in candidates:
            lifted_options = [grasp + [0.0, 0.0, lift] for lift in SIDE_LIFTS]
            poses = await self._preview_batch(
                [(start, orientation), (grasp, orientation)]
                + [(lifted, orientation) for lifted in lifted_options]
            )
            if poses[0] is not None and poses[1] is not None and any(poses[2:]):
                return start, grasp, orientation, lifted_options, poses[2:]
        return None

    async def _present_faces(
        self, cameras: list, grasp_rotation: np.ndarray, grasp_position: np.ndarray,
        lifted: np.ndarray, lifted_orientation, center: np.ndarray, object_top: float,
        width: float, depth: float, label: str, settle: float,
    ) -> list[View]:
        """Tip the held object so its bottom, flanks and back each face the first fixed
        camera in turn, photographing each. Poses keep the whole object above the mat."""
        eye = np.asarray(cameras[0].position)
        outward = unit(np.array([eye[0], eye[1], 0.0]))
        grip_height = float(grasp_position[2])
        reach_out = float(np.hypot(max(grip_height, object_top - grip_height), max(width, depth) / 2))
        lowest = reach_out + 0.015
        heights = [height for height in PRESENT_HEIGHTS if height >= lowest] or [max(PRESENT_HEIGHTS)]
        base_heading = math.atan2(outward[1], outward[0])
        requests = []
        for reach in PRESENT_REACHES:
            for height in heights:
                position = reach * outward + np.array([0.0, 0.0, height])
                for elevation in PRESENT_ELEVATIONS_DEG:
                    for heading in PRESENT_HEADINGS_DEG:
                        h = base_heading + math.radians(heading)
                        e = math.radians(elevation)
                        direction = [math.cos(e) * math.cos(h), math.cos(e) * math.sin(h), math.sin(e)]
                        for yaw in JAW_YAWS:
                            requests.append((position, GraspOrientation(
                                approach=ApproachDirection(direction), jaw_yaw_radians=yaw
                            )))
        poses = await self._preview_batch(requests)
        radial = unit(np.array([center[0], center[1], 0.0]))
        faces = {
            "bottom": np.array([0.0, 0.0, -1.0]),
            "left flank": np.array([-radial[1], radial[0], 0.0]),
            "right flank": np.array([radial[1], -radial[0], 0.0]),
            "back (side facing the arm)": -radial,
        }
        best: dict[str, tuple[float, tuple]] = {}
        for request, pose in zip(requests, poses, strict=True):
            if pose is None:
                continue
            rotation = quaternion_to_matrix(xyzw_to_wxyz(pose.quaternion)) @ grasp_rotation.T
            translation = np.asarray(pose.position) - rotation @ grasp_position
            toward_eye = unit(eye - (rotation @ center + translation))
            for face, normal in faces.items():
                angle = math.degrees(math.acos(float(np.clip((rotation @ normal) @ toward_eye, -1, 1))))
                if angle <= SIDE_FACE_MAX_DEGREES and angle < best.get(face, (999.0,))[0]:
                    best[face] = (angle, request)
        views: list[View] = []
        for face, (angle, (position, orientation)) in best.items():
            async with self._watched(
                "contact",
                f"{label} stays held between the jaws while the arm lifts and tips it to show "
                "its " + face + " to the fixed camera. It does not slip, drop or hit the table.",
            ):
                result = await self._move(position, orientation, PUSH_SPEED)
            if not result.completed:
                print(f"present {face}: move {result.outcome}: {result.detail}", flush=True)
                if str(result.outcome) in TRIP_OUTCOMES:
                    break
                continue
            await asyncio.sleep(settle)
            now = await self.arm.state()
            rotation = quaternion_to_matrix(xyzw_to_wxyz(now.tool.quaternion)) @ grasp_rotation.T
            translation = np.asarray(now.tool.position) - rotation @ grasp_position
            for camera in cameras:
                frame = await self.station.camera_jpeg(camera.name)
                camera_rotation = quaternion_to_matrix(np.asarray(camera.quaternion_wxyz))
                views.append(self._record_view(
                    frame.jpeg,
                    f"{label} {face} ({camera.name})",
                    position=rotation.T @ (np.asarray(camera.position) - translation),
                    quaternion=matrix_to_quaternion(rotation.T @ camera_rotation),
                    state=now,
                    request={
                        "presented_face": face,
                        "planned_face_angle_deg": round(angle, 1),
                        "gripper_opening": round(float(now.gripper_opening or 0.0), 3),
                    },
                    camera=camera.name,
                    fovy=camera.fovy,
                ))
            # Back to the lifted grasp pose between faces, so each tip starts from a known place.
            await self._move(lifted, lifted_orientation, PUSH_SPEED)
        if not best:
            print("present faces: no reachable pose shows any face to the fixed camera", flush=True)
        return views

    async def _show_underside(
        self, cameras: list, grasp_rotation: np.ndarray, grasp_position: np.ndarray, label: str,
        *, sway: str = "", settle: float = SHOW_SETTLE_SECONDS,
    ) -> list[View]:
        """Hold the object up with the fingers pointing at the first fixed camera, so that
        camera sees the face that rested on the table. Returns no views when the arm cannot
        reach such a pose; the caller still puts the object back."""
        eye = np.asarray(cameras[0].position)
        outward = unit(np.array([eye[0], eye[1], 0.0]))
        requests = []
        for height in UNDERSIDE_HEIGHTS:
            for reach in UNDERSIDE_REACHES:
                position = reach * outward + np.array([0.0, 0.0, height])
                toward_camera = ApproachDirection(unit(eye - position).tolist())
                for yaw in JAW_YAWS:
                    requests.append(
                        (position, GraspOrientation(approach=toward_camera, jaw_yaw_radians=yaw))
                    )
        poses = await self._preview_batch(requests)
        choice = next(
            (request for request, pose in zip(requests, poses, strict=True) if pose), None
        )
        if choice is None:
            print("underside view: no reachable pose faces the fixed camera", flush=True)
            return []
        async with self._watched(
            "contact",
            f"{label} stays held between the jaws while it is lifted and tipped toward "
            "the fixed camera. It does not slip or drop." + sway,
        ):
            result = await self._move(choice[0], choice[1], PUSH_SPEED)
        if not result.completed:
            print(f"underside view: move {result.outcome}: {result.detail}", flush=True)
            return []
        await asyncio.sleep(settle)
        now = await self.arm.state()
        # Object motion since the grasp, M = T_now * T_grasp^-1.
        rotation = quaternion_to_matrix(xyzw_to_wxyz(now.tool.quaternion)) @ grasp_rotation.T
        translation = np.asarray(now.tool.position) - rotation @ grasp_position
        views = []
        for camera in cameras:
            frame = await self.station.camera_jpeg(camera.name)
            camera_rotation = quaternion_to_matrix(np.asarray(camera.quaternion_wxyz))
            views.append(self._record_view(
                frame.jpeg,
                f"{label} underside ({camera.name})",
                position=rotation.T @ (np.asarray(camera.position) - translation),
                quaternion=matrix_to_quaternion(rotation.T @ camera_rotation),
                state=now,
                request={
                    "object_underside": True,
                    "gripper_opening": round(float(now.gripper_opening or 0.0), 3),
                },
                camera=camera.name,
                fovy=camera.fovy,
            ))
        return views

    def _record_view(
        self, jpeg: bytes, label: str, *, position, quaternion, state, request, camera, fovy
    ) -> View:
        view_id = len(self.views)
        path = self.run_directory / "views" / f"{view_id:03d}.jpg"
        path.write_bytes(jpeg)
        view = View(
            id=view_id,
            label=label,
            image=str(path),
            camera_position=np.asarray(position, dtype=float).tolist(),
            camera_quaternion_wxyz=np.asarray(quaternion, dtype=float).tolist(),
            tool_position=list(state.tool.position) if state.tool else [],
            tool_quaternion_xyzw=list(state.tool.quaternion) if state.tool else [],
            joints=list(state.measured_joints or []),
            gripper_opening=state.gripper_opening,
            request=request,
            camera=camera,
            fovy=fovy,
        )
        self.views.append(view)
        self._save_index()
        return view

    async def _plan_poke(
        self, start: np.ndarray, end: np.ndarray, direction: np.ndarray
    ) -> GraspOrientation:
        """An orientation reachable at both ends of the push, gripper axis close to it."""
        heading = math.degrees(math.atan2(direction[1], direction[0])) if np.hypot(
            direction[0], direction[1]
        ) > 1e-3 else 0.0
        target_heading = math.degrees(math.atan2(start[1], start[0]))
        requests, orientations = [], []
        for approach_elevation in range(90, 9, -10):
            approach = viewing_direction(
                start, approach_elevation, 0.0 if heading == 0.0 else heading - target_heading
            )
            for yaw in JAW_YAWS:
                orientation = GraspOrientation(
                    approach=ApproachDirection(approach.tolist()), jaw_yaw_radians=yaw
                )
                orientations.append((orientation, approach))
                requests.extend([(start, orientation), (end, orientation)])
        poses = await self._preview_batch(requests)
        best = None
        for index, (orientation, approach) in enumerate(orientations):
            if poses[2 * index] is None or poses[2 * index + 1] is None:
                continue
            misalignment = math.degrees(math.acos(np.clip(approach @ direction, -1, 1)))
            if best is None or misalignment < best[0]:
                best = (misalignment, orientation)
        if best is None:
            raise MotionRefused("no gripper orientation reaches both ends of that push")
        return best[1]

    async def poke(
        self, contact: np.ndarray, direction: np.ndarray, depth: float, label: str
    ) -> Poke:
        direction = unit(direction)
        start = contact - POKE_STANDOFF * direction
        end = contact + depth * direction
        orientation = await self._plan_poke(start, end, direction)
        await self.go_ready()
        await self.moving.set_gripper(0.0)  # closed fingers make a blunt probe
        result = await self._move(start, orientation, TRAVEL_SPEED)
        if not result.completed:
            raise MotionRefused(f"approach {result.outcome}: {result.detail}")
        before = await self.capture(f"{label}: before")
        pushed = await self._move(end, orientation, PUSH_SPEED)
        pressed_state = await self.arm.state()
        pressed = await self.capture(f"{label}: pressed")
        retreat = await self._move(start, orientation, TRAVEL_SPEED)
        after = await self.capture(f"{label}: after release")
        if not retreat.completed:
            raise MotionRefused(f"retreat {retreat.outcome}: {retreat.detail}")
        await self.go_ready()
        achieved = np.asarray(pressed_state.tool.position)
        shortfall = float(np.dot(end - achieved, direction))
        poke = Poke(
            id=len(self.pokes),
            label=label,
            contact_mm=mm(contact),
            direction=[round(float(value), 3) for value in direction],
            depth_mm=round(depth * 1000, 1),
            start_mm=mm(start),
            commanded_end_mm=mm(end),
            achieved_end_mm=mm(achieved),
            outcome=str(pushed.outcome),
            detail=pushed.detail,
            shortfall_mm=round(shortfall * 1000, 1),
            peak_efforts=[
                round(float(value), 3)
                for value in (pressed_state.measured_joint_efforts or [])
            ],
            views={"before": before.id, "pressed": pressed.id, "after": after.id},
            orientation_xyzw=list(pressed_state.tool.quaternion),
            scene_change_percent=scene_change_percent(before.image, after.image),
        )
        self.pokes.append(poke)
        self._save_index()
        return poke

    async def rehome(self) -> str:
        try:
            await self.go_ready()
        except MotionRefused as refusal:
            print(f"ready pose skipped: {refusal}")
        result = await self.moving.rehome()
        return str(result.outcome)

    def _save_index(self) -> None:
        index = {
            "wrist_camera": self.wrist_camera,
            "views": [asdict(view) for view in self.views],
            "pokes": [asdict(poke) for poke in self.pokes],
        }
        (self.run_directory / "captures.json").write_text(json.dumps(index, indent=2))
