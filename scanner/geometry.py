"""Frames and pose math shared by capture, rendering and pokes.

World frame is the RUA station frame: +X forward from the arm base, +Y left, +Z up,
tabletop at Z = 0, metres. Station quaternions are [x, y, z, w]; MuJoCo uses [w, x, y, z].
"""

import math

import mujoco
import numpy as np

# Wrist camera pose in the RUA tool frame, measured on the SO-101 soft-gripper-camera
# MuJoCo model (camera board frame vs. the station's reported tool pose). The real arm
# uses the same nominal mounting; refine with a calibration if renders drift.
TOOL_TO_CAMERA_POSITION = np.array([-0.00349, 0.06381, -0.0944])
TOOL_TO_CAMERA_QUATERNION = np.array([0.0, 0.0, 0.9763, 0.21644])  # wxyz
TOOL_TO_CAMERA_QUATERNION /= np.linalg.norm(TOOL_TO_CAMERA_QUATERNION)


def xyzw_to_wxyz(quaternion: list[float]) -> np.ndarray:
    x, y, z, w = quaternion
    return np.array([w, x, y, z])


def quaternion_to_matrix(quaternion_wxyz: np.ndarray) -> np.ndarray:
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion_wxyz, dtype=float))
    return matrix.reshape(3, 3)


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(matrix, dtype=float).flatten())
    return quaternion


def camera_pose_from_tool(
    tool_position: list[float], tool_quaternion_xyzw: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """World position and MuJoCo wxyz quaternion of the wrist camera."""
    tool_rotation = quaternion_to_matrix(xyzw_to_wxyz(tool_quaternion_xyzw))
    position = np.asarray(tool_position) + tool_rotation @ TOOL_TO_CAMERA_POSITION
    rotation = tool_rotation @ quaternion_to_matrix(TOOL_TO_CAMERA_QUATERNION)
    return position, matrix_to_quaternion(rotation)


def camera_view_axis(camera_quaternion_wxyz: np.ndarray) -> np.ndarray:
    """MuJoCo cameras look along their local -Z."""
    return quaternion_to_matrix(camera_quaternion_wxyz) @ np.array([0.0, 0.0, -1.0])


def unit(vector: list[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(array)
    if norm < 1e-9:
        raise ValueError("Direction must be nonzero")
    return array / norm


def viewing_direction(
    target: np.ndarray, elevation_degrees: float, heading_offset_degrees: float
) -> np.ndarray:
    """Unit vector from the viewpoint toward the target.

    Heading 0 looks outward from the arm base through the target, which is the only
    heading a 5-DOF SO-101 reaches without strain; elevation 90 looks straight down.
    """
    heading = math.atan2(target[1], target[0]) + math.radians(heading_offset_degrees)
    elevation = math.radians(elevation_degrees)
    return np.array(
        [
            math.cos(elevation) * math.cos(heading),
            math.cos(elevation) * math.sin(heading),
            -math.sin(elevation),
        ]
    )


def wrap_angle(angle: float) -> float:
    """Wrap to [0, 2π), the station's jaw-yaw range."""
    wrapped = angle % math.tau
    return 0.0 if math.isclose(wrapped, math.tau) else wrapped


def mm(vector: np.ndarray | list[float]) -> list[float]:
    return [round(float(value) * 1000, 1) for value in vector]
