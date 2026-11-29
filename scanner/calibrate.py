"""Calibrate a fixed scene camera with the arm: known fingertip positions vs. their pixels.

The workspace must be clear: the gripper visits a grid of points in front of the base
without going back to the ready pose between them.
"""

import asyncio
import io
import json
import math

import numpy as np
from hebbian_rua.client.contract.station_api import ApproachDirection, GraspOrientation
from PIL import Image, ImageDraw

from scanner import fixed_camera, pointing
from scanner.robot import JAW_YAWS, TRAVEL_SPEED, MotionRefused, ScannerRobot

# WHY: a fixed camera low in front of the arm (phone_pi) only sees about 13 cm above the
# mat, and less near the base; higher or closer points left the fingertip out of frame.
GRID_X = (0.20, 0.25, 0.30, 0.35)
GRID_Y = (-0.12, 0.0, 0.12)
GRID_Z = (0.04, 0.08, 0.12)
# Fingertips angled down or forward, so they face a camera in front of the arm; angled down
# first, which keeps the gripper body off the mat at the low points.
APPROACH_ELEVATIONS = (30, 60, 0)
CONCURRENT_LOOKUPS = 5


def _approach(point: np.ndarray, elevation_degrees: float) -> np.ndarray:
    heading = math.atan2(point[1], point[0])
    elevation = math.radians(elevation_degrees)
    return np.array([
        math.cos(elevation) * math.cos(heading),
        math.cos(elevation) * math.sin(heading),
        -math.sin(elevation),
    ])


async def _reachable_poses(robot: ScannerRobot) -> list[tuple[np.ndarray, GraspOrientation]]:
    """One reachable gripper orientation per grid point, visited in a snake order."""
    points = [
        np.array([x, y, z])
        for z in GRID_Z
        for row, y in enumerate(GRID_Y)
        for x in (GRID_X if (row % 2 == 0) else tuple(reversed(GRID_X)))
    ]
    requests, owners = [], []
    for index, point in enumerate(points):
        for elevation in APPROACH_ELEVATIONS:
            for yaw in JAW_YAWS:
                orientation = GraspOrientation(
                    approach=ApproachDirection(_approach(point, elevation).tolist()),
                    jaw_yaw_radians=yaw,
                )
                requests.append((point, orientation))
                owners.append(index)
    chosen: dict[int, tuple[np.ndarray, GraspOrientation]] = {}
    for (point, orientation), owner, pose in zip(
        requests, owners, await robot._preview_batch(requests), strict=True
    ):
        if pose is not None and owner not in chosen:
            chosen[owner] = (point, orientation)
    return [chosen[index] for index in sorted(chosen)]


async def calibrate(
    robot: ScannerRobot, camera: str, provider: str, model_name: str
) -> fixed_camera.FixedCamera:
    output = fixed_camera.CALIBRATION_DIRECTORY / camera
    output.mkdir(parents=True, exist_ok=True)
    poses = await _reachable_poses(robot)
    print(f"{len(poses)} reachable calibration points", flush=True)
    await robot.go_ready()
    await robot.moving.set_gripper(0.0)  # a closed gripper has one clear tip
    shots: list[tuple[np.ndarray, bytes]] = []
    for index, (point, orientation) in enumerate(poses):
        try:
            result = await robot._move(point, orientation, TRAVEL_SPEED)
        except MotionRefused as refusal:
            print(f"point {index}: refused ({refusal})", flush=True)
            continue
        if not result.completed:
            print(f"point {index}: {result.outcome}", flush=True)
            continue
        await asyncio.sleep(0.6)  # let the arm and a streamed camera settle
        tip = np.asarray((await robot.arm.state()).tool.position)
        frame = (await robot.station.camera_jpeg(camera)).jpeg
        (output / f"{index:02d}.jpg").write_bytes(frame)
        shots.append((tip, frame))
    await robot.go_ready()

    limit = asyncio.Semaphore(CONCURRENT_LOOKUPS)

    async def look(frame: bytes):
        async with limit:
            return await pointing.locate(frame, provider, model_name)

    found = await asyncio.gather(*(look(frame) for _tip, frame in shots))
    pairs = [(tip, pixel) for (tip, _frame), pixel in zip(shots, found, strict=True) if pixel]
    print(f"fingertips located in {len(pairs)} of {len(shots)} photos", flush=True)
    points = np.array([tip for tip, _pixel in pairs])
    pixels = np.array([pixel for _tip, pixel in pairs])
    width, height = Image.open(io.BytesIO(shots[0][1])).size
    camera_fit = fixed_camera.solve(camera, points, pixels, width, height)
    camera_fit.save()
    _overlay(camera_fit, shots[0][1], points, pixels, output / "overlay.png")
    (output / "points.json").write_text(
        json.dumps({"points_m": points.tolist(), "pixels": pixels.tolist()}, indent=2)
    )
    return camera_fit


def _overlay(camera, frame: bytes, points, pixels, path) -> None:
    """Detected fingertips (red) and where the fitted camera projects them (green)."""
    errors = fixed_camera.reprojection_errors(camera, points, pixels)
    image = Image.open(io.BytesIO(frame)).convert("RGB")
    draw = ImageDraw.Draw(image)
    projected = fixed_camera.project(camera, points)
    for (u, v), (pu, pv), error in zip(pixels, projected, errors, strict=True):
        draw.ellipse((u - 5, v - 5, u + 5, v + 5), outline=(255, 40, 40), width=2)
        draw.line((u, v, pu, pv), fill=(255, 255, 0), width=1)
        draw.ellipse((pu - 3, pv - 3, pu + 3, pv + 3), fill=(40, 255, 40))
        draw.text((u + 7, v - 7), f"{error:.0f}", fill=(255, 255, 255))
    draw.text(
        (8, 8),
        f"{camera.name}: rms {camera.rms_error_pixels} px over {camera.points_used} points, "
        f"fovy {camera.fovy} deg  (red detected, green fitted)",
        fill=(255, 255, 255),
    )
    image.save(path)
