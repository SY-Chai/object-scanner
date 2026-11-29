"""scanner: scan (Gemini or OpenAI agent), selftest (no LLM), calibrate, models, twin, view."""

import argparse
import asyncio
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from hebbian_rua import StationClient
from opentelemetry import trace

from scanner import model as mjcf
from scanner.robot import MotionRefused, ScannerRobot

PROJECT = Path(__file__).resolve().parents[1]
RUA_ENVIRONMENT = PROJECT.parent / "examples" / "mujoco_sim" / "environment.xml"
DEFAULT_TARGET_MM = [250.0, 0.0, 30.0]
PROVIDER_SETTINGS = {
    # provider: (model variable, key variable, where to get a key)
    "gemini": ("GEMINI_MODEL", "GEMINI_API_KEY", "Google AI Studio"),
    "openai": ("OPENAI_MODEL", "OPENAI_API_KEY", "platform.openai.com"),
}
DEFAULT_TASK = (
    "Scan the object on the table and build an interactive MuJoCo model of it. "
    "Find its dimensions, colours, any moving parts and how they move."
)


def _vector(text: str) -> list[float]:
    values = [float(part) for part in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected x,y,z")
    return values


async def _pick_wrist_camera(station: StationClient, requested: str | None) -> str:
    names = await station.camera_names()
    if requested:
        if requested not in names:
            raise SystemExit(f"No camera {requested!r}; the station has {names}")
        return requested
    for candidate in ("wrist", "sim_wrist"):
        if candidate in names:
            return candidate
    raise SystemExit(f"No wrist camera found; pass --wrist-camera from {names}")


def _run_directory(name: str) -> Path:
    directory = PROJECT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    directory.mkdir(parents=True)
    return directory


async def scan(arguments: argparse.Namespace) -> None:
    from scanner.agent import ScannerAgent

    model_variable, key_variable, key_source = PROVIDER_SETTINGS[arguments.provider]
    model_name = arguments.model or os.environ.get(model_variable)
    if not model_name:
        raise SystemExit(
            f"Set {model_variable} or pass --model "
            f"(see `scanner models --provider {arguments.provider}`)."
        )
    if not os.environ.get(key_variable):
        raise SystemExit(f"Set {key_variable} ({key_source}) in .env or the environment.")
    print(f"Provider: {arguments.provider}, model: {model_name}")
    run_directory = _run_directory("scan")
    async with StationClient() as station, AsyncExitStack() as models:
        arm = await station.resolve_arm_name(arguments.arm)
        camera = await _pick_wrist_camera(station, arguments.wrist_camera)
        async with station.holding_lease("object scanner", required_cameras=[camera]) as lease:
            robot = ScannerRobot(
                station, lease, arm, camera, run_directory,
                auto_approve_recovery=arguments.sim,
            )
            await robot.ensure_enabled()
            if arguments.fast_model:
                from scanner.fast_slow_agent import FastDecision, open_model
                from scanner.supervision import FastSupervisor

                robot.supervisor = FastSupervisor(
                    station,
                    arm,
                    [camera],
                    await open_model(
                        models,
                        arguments.fast_provider,
                        arguments.fast_model,
                        FastDecision,
                        effort="low",
                        fast=True,
                        tracer_provider=trace.NoOpTracerProvider(),
                    ),
                    optional_cameras=arguments.watch_camera,
                    people_expected=arguments.people_nearby,
                )
                print(
                    f"Fast supervision: {arguments.fast_provider} {arguments.fast_model} "
                    f"watching {[camera, *arguments.watch_camera]}"
                )
            agent = ScannerAgent(
                robot,
                model_name,
                arguments.target_mm,
                arguments.fovy,
                run_directory,
                provider=arguments.provider,
                loose_object=not arguments.fixed_object,
                min_coverage=arguments.min_coverage,
            )
            try:
                await agent.run(arguments.task, arguments.max_turns)
            finally:
                print(f"rehome: {await robot.rehome()}")
    print(f"Run saved in {run_directory}")
    if agent.model_path:
        print(f"Model: {agent.model_path}\nView it: uv run scanner view {agent.model_path}")


async def selftest(arguments: argparse.Namespace) -> None:
    """Exercise capture, rendering and poke replay against the sim ground truth."""
    run_directory = _run_directory("selftest")
    target = np.asarray(arguments.target_mm) / 1000
    async with StationClient() as station:
        arm = await station.resolve_arm_name(arguments.arm)
        camera = await _pick_wrist_camera(station, arguments.wrist_camera)
        async with station.holding_lease("scanner selftest", required_cameras=[camera]) as lease:
            robot = ScannerRobot(
                station, lease, arm, camera, run_directory,
                auto_approve_recovery=arguments.sim,
            )
            await robot.ensure_enabled()
            for elevation, heading in [(80, 0), (65, 0), (50, 0), (35, 0)]:
                try:
                    view = await robot.look_at(
                        target, elevation, heading, 0.17, f"survey el{elevation} hd{heading}"
                    )
                    print("view", view.summary())
                except MotionRefused as refusal:
                    print(f"view el{elevation} hd{heading} refused: {refusal}")
            try:
                poke = await robot.poke(
                    np.array([0.255, 0.0, 0.072]), np.array([0.0, 0.0, -1.0]), 0.02, "press lid middle"
                )
                print("poke", poke.summary())
            except MotionRefused as refusal:
                poke = None
                print(f"poke refused: {refusal}")
            print(f"rehome: {await robot.rehome()}")

    # The ground-truth object, rewritten as an agent would write it, proves that the
    # render path lines up: REAL and MODEL panels should look nearly identical.
    reference = run_directory / "model" / "object.xml"
    reference.parent.mkdir(exist_ok=True)
    reference.write_text(GROUND_TRUTH_OBJECT)
    survey = [view.id for view in robot.views if ":" not in view.label]
    report, composites = mjcf.compare_views(reference, robot.views, survey, arguments.fovy)
    print("settle", report.summary())
    for view_id, image in composites.items():
        (run_directory / f"compare_view{view_id}.jpg").write_bytes(image)
    if poke is not None:
        result, images = mjcf.replay_poke(reference, robot.views, poke, arguments.fovy)
        print("replay", result)
        for phase, image in images.items():
            (run_directory / f"replay_poke{poke.id}_{phase}.jpg").write_bytes(image)
    print(f"Selftest output: {run_directory}")


GROUND_TRUTH_OBJECT = """\
<mujoco model="reference_box">
  <compiler angle="degree"/>
  <asset>
    <texture type="2d" name="lid_pattern" builtin="checker" rgb1="0.95 0.85 0.2"
      rgb2="0.15 0.15 0.6" width="64" height="64"/>
    <material name="lid_pattern" texture="lid_pattern" texrepeat="3 2"/>
    <material name="box_wood" rgba="0.75 0.35 0.15 1"/>
  </asset>
  <worldbody>
    <body name="object" pos="0.25 0 0.02">
      <geom type="box" size="0.04 0.03 0.02" material="box_wood" mass="0.08"/>
      <body name="lid" pos="0.04 0 0.02">
        <joint name="lid_hinge" type="hinge" axis="0 1 0" range="0 110"
          stiffness="0.05" springref="45" damping="0.002"/>
        <geom type="box" pos="-0.04 0 0.004" size="0.04 0.03 0.004"
          material="lid_pattern" mass="0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


async def calibrate_camera(arguments: argparse.Namespace) -> None:
    """Find where a fixed camera is, so the scanner can render models from its viewpoint."""
    from scanner.calibrate import calibrate

    model_variable, key_variable, key_source = PROVIDER_SETTINGS[arguments.provider]
    model_name = arguments.model or os.environ.get(model_variable)
    if not model_name or not os.environ.get(key_variable):
        raise SystemExit(f"Set {model_variable} and {key_variable} ({key_source}).")
    print(
        f"Calibrating {arguments.camera}. Clear the workspace: the gripper visits points "
        "up to 32 cm out and 20 cm up without returning to the ready pose between them.",
        flush=True,
    )
    async with StationClient() as station:
        names = await station.camera_names()
        if arguments.camera not in names:
            raise SystemExit(f"No camera {arguments.camera!r}; the station has {names}")
        arm = await station.resolve_arm_name(arguments.arm)
        async with station.holding_lease(
            "scanner calibrate", required_cameras=[arguments.camera]
        ) as lease:
            robot = ScannerRobot(
                station, lease, arm, arguments.camera, _run_directory("calibrate"),
                auto_approve_recovery=arguments.sim,
            )
            await robot.ensure_enabled()
            try:
                camera = await calibrate(robot, arguments.camera, arguments.provider, model_name)
            finally:
                print(f"rehome: {await robot.rehome()}")
    print(
        f"{camera.name}: position {np.round(np.asarray(camera.position) * 1000).tolist()} mm, "
        f"fovy {camera.fovy} deg, rms error {camera.rms_error_pixels} px over "
        f"{camera.points_used} points"
    )
    print(f"Check the overlay: {PROJECT / 'calibration' / camera.name / 'overlay.png'}")
    if camera.rms_error_pixels > 0.02 * camera.height:
        print("Warning: the fit is loose; check the overlay and rerun with better lighting.")


def models(arguments: argparse.Namespace) -> None:
    if arguments.provider == "openai":
        from openai import OpenAI

        for entry in sorted(OpenAI().models.list(), key=lambda entry: entry.id):
            print(entry.id)
        return
    from google import genai

    client = genai.Client()
    for entry in client.models.list():
        actions = entry.supported_actions or []
        if "generateContent" in actions:
            print(entry.name.removeprefix("models/"), "-", entry.display_name)


def twin(arguments: argparse.Namespace) -> None:
    output = arguments.object.parent / "twin_world.xml"
    mjcf.twin_world(arguments.object, RUA_ENVIRONMENT, output)
    print(f"Twin world: {output}")
    print(
        "Run it in the RUA simulator:\n"
        "  uv run --project ../examples/mujoco_sim python sim/run_world.py "
        f"--socket-directory /tmp/hebbian-station --world {output}"
    )


def view(arguments: argparse.Namespace) -> None:
    # The standalone viewer runs under plain python on every platform; mjpython is only
    # for launch_passive (see sim/run_world.py) and crashes this launcher on macOS.
    staged = mjcf.staged_copy(arguments.object)
    os.execv(sys.executable, [sys.executable, "-m", "mujoco.viewer", f"--mjcf={staged}"])


def main() -> None:
    load_dotenv(PROJECT / ".env")
    parser = argparse.ArgumentParser(prog="scanner", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def provider_option(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--provider", choices=sorted(PROVIDER_SETTINGS),
            default=os.environ.get("SCANNER_PROVIDER", "gemini"),
            help="Model provider (default: $SCANNER_PROVIDER, else gemini).",
        )

    def station_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--arm", help="Arm name (default: the station's only arm).")
        command.add_argument("--wrist-camera", help="Default: wrist, else sim_wrist.")
        command.add_argument(
            "--target-mm", type=_vector, default=DEFAULT_TARGET_MM,
            help="Rough object centre x,y,z in mm (default 250,0,30).",
        )
        command.add_argument(
            "--fovy", type=float, default=float(os.environ.get("SCANNER_WRIST_FOVY", 75.0)),
            help="Wrist camera vertical field of view in degrees (sim: 75).",
        )
        command.add_argument(
            "--sim", action="store_true",
            help="Simulation: approve recovery after a protective stop without asking.",
        )

    scan_command = commands.add_parser("scan", help="Run the scanning agent.")
    station_options(scan_command)
    provider_option(scan_command)
    scan_command.add_argument(
        "--model", help="Model ID (default: $GEMINI_MODEL or $OPENAI_MODEL for the provider)."
    )
    scan_command.add_argument(
        "--fixed-object", action="store_true",
        help="The object is taped down: allow sideways pokes and model it without a freejoint "
        "(default: loose on the table).",
    )
    scan_command.add_argument("--task", default=DEFAULT_TASK)
    scan_command.add_argument(
        "--min-coverage", type=float, default=85.0,
        help="Percent of each part's surface that photos must have seen before the "
        "agent may finish (default 85).",
    )
    scan_command.add_argument(
        "--fast-provider", choices=["openai", "anthropic", "gemini"], default="anthropic",
        help="Provider of the fast model that watches pick_and_show moves.",
    )
    scan_command.add_argument(
        "--fast-model",
        help="Fast model ID (e.g. claude-haiku-5-5). Without it, moves run unsupervised.",
    )
    scan_command.add_argument(
        "--watch-camera", action="append", default=[],
        help="Extra station camera the fast model sees, e.g. phone_pi. Repeatable.",
    )
    scan_command.add_argument(
        "--people-nearby", action="store_true",
        help="People work beside the arm: the fast model does not stop for hands in view.",
    )
    scan_command.add_argument("--max-turns", type=int, default=40)
    scan_command.set_defaults(handler=lambda a: asyncio.run(scan(a)))

    selftest_command = commands.add_parser("selftest", help="Check the pipeline without Gemini.")
    station_options(selftest_command)
    selftest_command.set_defaults(handler=lambda a: asyncio.run(selftest(a)))

    calibrate_command = commands.add_parser(
        "calibrate", help="Locate a fixed camera (e.g. phone_front) using the arm."
    )
    station_options(calibrate_command)
    provider_option(calibrate_command)
    calibrate_command.add_argument("--camera", required=True, help="Station camera name.")
    calibrate_command.add_argument("--model", help="Vision model for finding the fingertips.")
    calibrate_command.set_defaults(handler=lambda a: asyncio.run(calibrate_camera(a)))

    models_command = commands.add_parser("models", help="List models your key can use.")
    provider_option(models_command)
    models_command.set_defaults(handler=models)

    twin_command = commands.add_parser("twin", help="Merge a model into a RUA sim world.")
    twin_command.add_argument("object", type=Path)
    twin_command.set_defaults(handler=twin)

    view_command = commands.add_parser("view", help="Open a model in the MuJoCo viewer.")
    view_command.add_argument("object", type=Path)
    view_command.set_defaults(handler=view)

    arguments = parser.parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
