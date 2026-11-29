"""Run RUA's MuJoCo fixture with a custom world (floor, lights and test objects).

The fixture in examples/mujoco_sim always loads its bundled environment.xml. This
launcher swaps in another world file and otherwise runs the fixture unchanged.
`--viewer` also opens MuJoCo's interactive 3D window; on macOS run it with mjpython:

    uv run --project ../examples/mujoco_sim mjpython sim/run_world.py \
        --socket-directory /tmp/hebbian-station --world sim/worlds/spring_lid_box.xml --viewer
"""

import argparse
import sys
import threading
import time
from functools import partial
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "examples" / "mujoco_sim"
sys.path.insert(0, str(FIXTURE))

import run  # noqa: E402  (the fixture's entry module)
from mujoco_runtime import mujoco  # noqa: E402
from settings import MujocoSettings  # noqa: E402

VIEWER_FRAME_SECONDS = 1 / 30


def with_viewer(serve_plants):
    """Wrap the fixture's physics loop so a passive viewer redraws at ~30 fps."""
    import mujoco.viewer

    def serve(model, data, arms, socket_directory, *, after_step=None, **options):
        handle = mujoco.viewer.launch_passive(model, data)
        last_frame = 0.0

        def step_then_draw() -> None:
            nonlocal last_frame
            if after_step is not None:
                after_step()
            now = time.monotonic()
            if now - last_frame >= VIEWER_FRAME_SECONDS and handle.is_running():
                handle.sync()
                last_frame = now

        try:
            serve_plants(
                model, data, arms, socket_directory, after_step=step_then_draw, **options
            )
        finally:
            handle.close()

    return serve


WORLD_OVERVIEW_CAMERA = "overview"
# WHY: the fixture keeps the real arm's 10 % gripper force cap but the model's full jaw
# damping, so the jaw moves under 0.5 rad/s. The station's stall check reads that as
# "holding an object or blocked" and stops it, so in simulation the gripper never opens.
# Less damping keeps the same grip force and lets the jaw move at a realistic speed.
GRIPPER_DAMPING_SCALE = 0.1


def with_world_overview(build_scene, overview_camera):
    """Serve the world's own camera named "overview" as the overview feed, if it has one,
    and make the simulated gripper usable (see GRIPPER_DAMPING_SCALE).

    WHY: the fixture only publishes a fixed overview and the wrist cameras; this lets a
    world file place a stand-in for a real fixed camera (such as a Raspberry Pi camera in
    front of the arm) without changing the fixture.
    """
    built: dict[str, object] = {}

    def build(configs, settings):
        model, data = build_scene(configs, settings)
        for joint_id in range(model.njnt):
            if model.joint(joint_id).name.endswith("gripper"):
                model.dof_damping[model.jnt_dofadr[joint_id]] *= GRIPPER_DAMPING_SCALE
        built["model"] = model
        return model, data

    def overview(configs):
        model = built.get("model")
        if model is not None and mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, WORLD_OVERVIEW_CAMERA
        ) >= 0:
            return WORLD_OVERVIEW_CAMERA
        return overview_camera(configs)

    return build, overview


def quiet_abandoned_frames() -> None:
    """Report a camera request whose requester hung up in one line, not a traceback.

    WHY: the media companion opens a connection per frame and gives up after a few
    seconds; so does any HTTP client that cancels (a stopped scan, a reloaded page). The
    sim renders at most one frame per physics step, so a slow frame can finish after the
    requester left, and the fixture's per-connection thread then dies on BrokenPipeError.
    Nothing else is affected: the next request opens a new connection.
    """
    default = threading.excepthook

    def hook(arguments: threading.ExceptHookArgs) -> None:
        if issubclass(arguments.exc_type, (BrokenPipeError, ConnectionResetError)):
            print(
                f"camera frame dropped: its requester hung up ({arguments.exc_type.__name__})",
                flush=True,
            )
            return
        default(arguments)

    threading.excepthook = hook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket-directory", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo 3D window.")
    arguments = parser.parse_args()
    world = arguments.world.resolve()
    if not world.is_file():
        raise SystemExit(f"No world file at {world}")
    # WHY: run.main constructs MujocoSettings() itself and calls serve_plants by name;
    # rebinding those names injects our world and viewer without copying the fixture.
    run.MujocoSettings = partial(MujocoSettings, environment=world)
    run.build_scene, run.overview_camera = with_world_overview(
        run.build_scene, run.overview_camera
    )
    if arguments.viewer:
        run.serve_plants = with_viewer(run.serve_plants)
    quiet_abandoned_frames()
    print(f"MuJoCo world: {world} (mujoco {mujoco.__version__})", flush=True)
    run.main(arguments.socket_directory)


if __name__ == "__main__":
    main()
