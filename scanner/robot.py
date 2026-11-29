"""Arm actions the agent uses: aim the wrist camera, capture, poke and rehome.

Everything goes through the RUA SDK under one control lease, so the station's joint
limits, surface guard and protective stops apply to every motion.
"""

import asyncio
import json
import math
import uuid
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

from scanner.geometry import (
    camera_pose_from_tool,
    camera_view_axis,
    mm,
    unit,
    viewing_direction,
)

TRAVEL_SPEED = JointSpeedRadiansPerSecond(0.8)
PUSH_SPEED = JointSpeedRadiansPerSecond(0.25)
MINIMUM_TOOL_HEIGHT = 0.02  # metres above the tabletop for camera viewpoints
POKE_STANDOFF = 0.04  # metres back from the contact point before pushing
# Accept a projected pose this close to the request even if not "within tolerance".
ACCEPT_POSITION_ERROR = 0.008
ACCEPT_ORIENTATION_ERROR = math.radians(12)
CAMERA_SETTLE_SECONDS = 0.4
TOOL_STANDOFFS = (0.05, 0.065, 0.08, 0.095, 0.11)  # fingertips to target, metres
JAW_YAWS = tuple(k * math.pi / 2 for k in range(4))
PREVIEW_BATCH = 64
MAX_AIM_ERROR_DEGREES = 20.0
# shoulder_pan, shoulder_lift, elbow_flex, wrist_flex (rad): gripper ~25 cm up, over the base
READY_JOINTS = (0.0, -1.7, 1.3, 0.0)
TRIP_OUTCOMES = {"tripped", "faulted", "interrupted", "timed_out"}
RECOVERY_TIMEOUT_SECONDS = 15.0


class MotionRefused(Exception):
    """The station could not reach or would not run a requested motion."""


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

    def summary(self) -> dict:
        axis = camera_view_axis(np.array(self.camera_quaternion_wxyz))
        return {
            "view_id": self.id,
            "label": self.label,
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

    async def capture(self, label: str, request: dict | None = None) -> View:
        await asyncio.sleep(CAMERA_SETTLE_SECONDS)
        state = await self.arm.state()
        if state.tool is None:
            raise MotionRefused("The arm has no tool pose yet; is it enabled?")
        frame = await self.station.camera_jpeg(self.wrist_camera)
        view_id = len(self.views)
        path = self.run_directory / "views" / f"{view_id:03d}.jpg"
        path.write_bytes(frame.jpeg)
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
            request=request or {},
        )
        self.views.append(view)
        self._save_index()
        return view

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
        result = await self.moving.move_to_pose(
            WorldPositionMeters(position.tolist()), orientation, max_joint_speed=speed
        )
        self._at_ready = False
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
        roll = (await self.arm.state()).measured_joints[4]
        result = await self.moving.move_to_joints(
            [*READY_JOINTS, roll], max_joint_speed=TRAVEL_SPEED
        )
        if str(result.outcome) in TRIP_OUTCOMES:
            await self._recover(f"{result.outcome}: {result.detail}")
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
