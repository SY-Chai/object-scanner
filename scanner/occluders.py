"""Put the SO-101 into texture visibility renders, so its jaws and links are never painted
onto the object.

The wrist camera rides on the gripper, so the jaws sit in front of the object in every
wrist photo, and the arm's links cross the fixed cameras' views. The texture baker
depth-renders the model from each photo's camera; with the arm in that render, posed as it
was for the photo, the arm hides the texels behind it.

A wrist photo poses the arm so its own wrist camera lands exactly on the photo's recorded
camera pose: the jaws then line up with the photo even where the recorded pose is a few
millimetres off. A fixed-camera photo moves the arm with the same rigid motion that turned
the camera's real pose into the recorded one (identity, unless pick_and_show recorded the
view in the object's original frame).
"""

from pathlib import Path

import mujoco
import numpy as np

from scanner import fixed_camera
from scanner.robot import View

RUA_ROOT = Path(__file__).resolve().parents[2]
ARM_MODEL_PATTERN = ".cache/so101-mujoco-model/*/**/robot-soft-gripper-camera.xml"
ARM_PREFIX = "scanner_arm_"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
GRIPPER_OPEN_RADIANS = 1.5  # profiles/so101-common.toml open_position_radians
# The simulator's wrist camera on the camera board (examples/mujoco_sim/scene.py).
CAMERA_BOARD = "wrist_camera_board_link"
CAMERA_ON_BOARD_POSITION = (0.0, 0.0, 0.016)
CAMERA_ON_BOARD_QUATERNION = (0.0, 1.0, 0.0, 0.0)
CAMERA_HOUSING = ("wrist_camera_mount_link", CAMERA_BOARD)


def arm_model_path() -> Path | None:
    # WHY: The model comes from the RUA checkout's cache when the scanner lives inside
    # one, and otherwise from this project's own .cache (same pinned files).
    for root in (RUA_ROOT, Path(__file__).resolve().parents[1]):
        found = next(iter(sorted(root.glob(ARM_MODEL_PATTERN))), None)
        if found is not None:
            return found
    return None


def add_arm(spec: mujoco.MjSpec) -> bool:
    """Attach the SO-101 under a mocap body; False when the RUA arm model is not prepared."""
    path = arm_model_path()
    if path is None:
        return False
    arm = mujoco.MjSpec.from_file(str(path))
    arm.body(CAMERA_BOARD).add_site(
        name="wrist_camera", pos=CAMERA_ON_BOARD_POSITION, quat=CAMERA_ON_BOARD_QUATERNION
    )
    # The camera's own mount and board sit around the lens, behind its image plane.
    for name in CAMERA_HOUSING:
        for geom in list(arm.body(name).geoms):
            arm.delete(geom)
    for geom in arm.geoms:
        geom.contype = 0
        geom.conaffinity = 0
    for option in ("timestep", "iterations", "ls_iterations", "impratio", "integrator", "cone"):
        setattr(arm.option, option, getattr(spec.option, option))  # silence attach conflicts
    mount = spec.worldbody.add_body(name="scanner_arm", mocap=True)
    mount.add_frame().attach_body(arm.worldbody.first_body(), ARM_PREFIX, "")
    return True


def _pose(position, quaternion) -> np.ndarray:
    matrix = np.eye(4)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quaternion, dtype=float))
    matrix[:3, :3] = rotation.reshape(3, 3)
    matrix[:3, 3] = position
    return matrix


def pose_arm(model: mujoco.MjModel, data: mujoco.MjData, view: View) -> bool:
    """Pose the arm as it was for this photo; False when the view lacks what that needs."""
    if len(view.joints) < len(ARM_JOINTS):
        return False
    for name, angle in zip(ARM_JOINTS, view.joints):
        data.qpos[model.joint(ARM_PREFIX + name).qposadr[0]] = angle
    opening = view.gripper_opening
    if opening is None:  # older runs: orbit views open the jaws, everything else closes them
        opening = 1.0 if "orbit" in view.label else 0.0
    data.qpos[model.joint(ARM_PREFIX + GRIPPER_JOINT).qposadr[0]] = (
        GRIPPER_OPEN_RADIANS * float(opening)
    )
    mocap = model.body("scanner_arm").mocapid[0]
    data.mocap_pos[mocap] = 0.0
    data.mocap_quat[mocap] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_kinematics(model, data)
    recorded = _pose(view.camera_position, view.camera_quaternion_wxyz)
    if view.camera is None:
        site = model.site(ARM_PREFIX + "wrist_camera").id
        actual = np.eye(4)
        actual[:3, :3] = data.site_xmat[site].reshape(3, 3)
        actual[:3, 3] = data.site_xpos[site]
    else:
        camera = fixed_camera.load(view.camera)
        if camera is None:
            return False
        actual = _pose(camera.position, camera.quaternion_wxyz)
    base = recorded @ np.linalg.inv(actual)
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, base[:3, :3].ravel())
    data.mocap_pos[mocap] = base[:3, 3]
    data.mocap_quat[mocap] = quaternion
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    return True


def hide_arm(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Move the arm far out of every view (for photos it cannot be posed for)."""
    data.mocap_pos[model.body("scanner_arm").mocapid[0]] = [0.0, 0.0, -100.0]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
