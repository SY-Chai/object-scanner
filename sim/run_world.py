"""Run RUA's MuJoCo fixture with a custom world (floor, lights and test objects).

The fixture in examples/mujoco_sim always loads its bundled environment.xml. This
launcher swaps in another world file and otherwise runs the fixture unchanged.
`--viewer` also opens MuJoCo's interactive 3D window; on macOS run it with mjpython:

    uv run --project ../examples/mujoco_sim mjpython sim/run_world.py \
        --socket-directory /tmp/hebbian-station --world sim/worlds/spring_lid_box.xml --viewer
"""

import argparse
import sys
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
    if arguments.viewer:
        run.serve_plants = with_viewer(run.serve_plants)
    print(f"MuJoCo world: {world} (mujoco {mujoco.__version__})", flush=True)
    run.main(arguments.socket_directory)


if __name__ == "__main__":
    main()
