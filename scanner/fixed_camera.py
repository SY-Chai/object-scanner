"""Fixed scene cameras (such as a Raspberry Pi camera facing the arm): calibration and pose.

A fixed camera only helps the model comparison if the scanner knows where it is. The arm
calibrates it: it moves the gripper to known points, a vision model finds the fingertips
in each photo, and a pinhole camera (focal length, rotation, position; principal point at
the image centre) is fitted to those point-pixel pairs.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

CALIBRATION_DIRECTORY = Path(__file__).resolve().parents[1] / "calibration"
MINIMUM_POINTS = 6
OUTLIER_FLOOR_PIXELS = 2.5  # never reject points closer than this to the fit


@dataclass
class FixedCamera:
    name: str
    position: list[float]  # metres, world frame
    quaternion_wxyz: list[float]  # MuJoCo camera frame: looks along local -Z, +Y up
    fovy: float  # vertical field of view, degrees
    width: int
    height: int
    rms_error_pixels: float
    points_used: int

    def save(self) -> Path:
        CALIBRATION_DIRECTORY.mkdir(exist_ok=True)
        path = CALIBRATION_DIRECTORY / f"{self.name}.json"
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def load(name: str) -> FixedCamera | None:
    path = CALIBRATION_DIRECTORY / f"{name}.json"
    if not path.is_file():
        return None
    return FixedCamera(**json.loads(path.read_text()))


def _rotation_from_vector(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def _vector_from_rotation(rotation: np.ndarray) -> np.ndarray:
    angle = math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1],
    ]) / (2 * math.sin(angle))
    return axis * angle


def _project(parameters: np.ndarray, points: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """OpenCV-style pinhole: x right, y down, z forward from the camera."""
    rotation = _rotation_from_vector(parameters[:3])
    camera = points @ rotation.T + parameters[3:6]
    return parameters[6] * camera[:, :2] / camera[:, 2:3] + centre


def _initial_guess(points: np.ndarray, pixels: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Direct linear transform for the 3x4 projection, split into focal length and pose."""
    rows = []
    for (x, y, z), (u, v) in zip(points, pixels - centre, strict=True):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        rows.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    projection = np.linalg.svd(np.asarray(rows))[2][-1].reshape(3, 4)
    # The SVD fixes the projection only up to sign; choose the one with a proper rotation.
    if np.linalg.det(projection[:, :3]) < 0:
        projection = -projection
    # RQ decomposition of the left 3x3 block: intrinsics (upper triangular) x rotation.
    flip = np.flipud(np.eye(3))
    q, r = np.linalg.qr((flip @ projection[:, :3]).T)
    intrinsics = flip @ r.T @ flip
    rotation = flip @ q.T
    signs = np.diag(np.sign(np.diag(intrinsics)))
    intrinsics, rotation = intrinsics @ signs, signs @ rotation
    # The intrinsics carry the projection's overall scale, so this is the true translation.
    translation = np.linalg.solve(intrinsics, projection[:, 3])
    focal = float((intrinsics[0, 0] + intrinsics[1, 1]) / 2 / intrinsics[2, 2])
    return np.concatenate([_vector_from_rotation(rotation), translation, [focal]])


def _refine(
    parameters: np.ndarray, points: np.ndarray, pixels: np.ndarray, centre: np.ndarray
) -> np.ndarray:
    """Levenberg-Marquardt on reprojection error with a numerical Jacobian."""
    damping = 1e-3

    def residual(candidate: np.ndarray) -> np.ndarray:
        return (_project(candidate, points, centre) - pixels).ravel()

    current = residual(parameters)
    for _ in range(200):
        jacobian = np.empty((current.size, parameters.size))
        for index in range(parameters.size):
            step = np.zeros_like(parameters)
            step[index] = 1e-6 * max(1.0, abs(parameters[index]))
            jacobian[:, index] = (residual(parameters + step) - current) / step[index]
        normal = jacobian.T @ jacobian
        update = np.linalg.solve(
            normal + damping * np.diag(np.diag(normal) + 1e-9), -jacobian.T @ current
        )
        candidate = parameters + update
        trial = residual(candidate)
        if trial @ trial < current @ current:
            parameters, current, damping = candidate, trial, damping / 3
            if np.linalg.norm(update) < 1e-10:
                break
        else:
            damping *= 5
    return parameters


def solve(
    name: str, points: np.ndarray, pixels: np.ndarray, width: int, height: int
) -> FixedCamera:
    """Fit the camera to world points (metres) and their pixel positions."""
    if len(points) < MINIMUM_POINTS:
        raise ValueError(f"need at least {MINIMUM_POINTS} located points, got {len(points)}")
    centre = np.array([width / 2, height / 2])
    inliers = np.ones(len(points), dtype=bool)
    # WHY: a fingertip the vision model misplaced, or one half hidden, drags the whole fit;
    # drop points far worse than the typical error and refit.
    for _ in range(3):
        parameters = _refine(
            _initial_guess(points[inliers], pixels[inliers], centre),
            points[inliers], pixels[inliers], centre,
        )
        errors = np.linalg.norm(_project(parameters, points, centre) - pixels, axis=1)
        limit = max(3.0 * float(np.median(errors[inliers])), OUTLIER_FLOOR_PIXELS)
        keep = errors <= limit
        if keep.sum() < MINIMUM_POINTS or np.array_equal(keep, inliers):
            break
        inliers = keep
    errors = errors[inliers]
    points = points[inliers]
    rotation = _rotation_from_vector(parameters[:3])
    position = -rotation.T @ parameters[3:6]
    # OpenCV camera axes -> MuJoCo camera axes (y up, looking along -z).
    camera_to_world = rotation.T @ np.diag([1.0, -1.0, -1.0])
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, camera_to_world.ravel())
    return FixedCamera(
        name=name,
        position=position.tolist(),
        quaternion_wxyz=quaternion.tolist(),
        fovy=round(math.degrees(2 * math.atan(height / 2 / parameters[6])), 2),
        width=width,
        height=height,
        rms_error_pixels=round(float(np.sqrt(np.mean(errors**2))), 2),
        points_used=len(points),
    )


def project(camera: FixedCamera, points: np.ndarray) -> np.ndarray:
    """Pixel positions of world points (metres) in a calibrated camera's image."""
    camera_to_world = np.zeros(9)
    mujoco.mju_quat2Mat(camera_to_world, np.asarray(camera.quaternion_wxyz, dtype=float))
    rotation = (camera_to_world.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])).T
    translation = -rotation @ np.asarray(camera.position)
    focal = camera.height / 2 / math.tan(math.radians(camera.fovy) / 2)
    parameters = np.concatenate([_vector_from_rotation(rotation), translation, [focal]])
    return _project(parameters, np.asarray(points), np.array([camera.width / 2, camera.height / 2]))


def reprojection_errors(camera: FixedCamera, points: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Pixel error per point for a saved calibration (for overlays and outlier checks)."""
    return np.linalg.norm(project(camera, points) - np.asarray(pixels), axis=1)
