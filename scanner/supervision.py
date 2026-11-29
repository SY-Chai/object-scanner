"""Fast-model supervision for the scanner's own arm moves.

The scanning agent is the slow model: it decides what to grasp and where. While one
of its moves runs, a small fast model looks at fresh camera frames and arm state and
stops the arm when the scene no longer matches what the move expects."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager

from hebbian_rua import StationClient
from pydantic import ValidationError

from scanner.fast_slow_agent import (
    FAST_SYSTEM_PROMPT,
    PEOPLE_EXPECTED_NOTE,
    FastDecision,
    JsonModel,
    ObservationUnavailable,
    Phase,
    capture_observation,
    decision_after_failure,
    describe_arm,
    strict_schema,
)
from scanner.robot import MotionRefused

TICK_FLOOR_SECONDS = 0.25


class FastSupervisor:
    def __init__(
        self,
        station: StationClient,
        arm: str,
        cameras: Sequence[str],
        model: JsonModel,
        *,
        optional_cameras: Sequence[str] = (),
        timeout_seconds: float = 10.0,
        people_expected: bool = False,
        stop: Callable[[], Awaitable[object]] | None = None,
        announce: Callable[[str], None] = print,
    ) -> None:
        self.station = station
        self.arm = arm
        self.cameras = list(cameras)
        self.optional_cameras = list(optional_cameras)
        self.model = model
        self.timeout_seconds = timeout_seconds
        # ROBOT-SAFETY: Stopping brakes and holds with torque on. The watcher never
        # disables the arm.
        self.stop = stop or station.arm(arm).stop
        self.announce = announce
        self.ticks: list[dict] = []
        # WHY: The scanner's moves are fixed once started, so an offset cannot be
        # applied. A correct or replan answer stops the move and its reason goes back
        # to the scanning agent, which plans again.
        self.system = FAST_SYSTEM_PROMPT.format(
            schema=json.dumps(strict_schema(FastDecision)), max_mm=0, max_degrees=0
        ) + (
            "\nThis move cannot take an offset. If it needs one, answer replan and say "
            "which way the target is off."
        ) + (PEOPLE_EXPECTED_NOTE if people_expected else "")

    async def tick(self, phase: Phase, expectation: str) -> FastDecision:
        failure: str | None = None
        decision: FastDecision | None = None
        frame_age: float | None = None
        started = time.monotonic()
        try:
            observation = await capture_observation(
                self.station, self.arm, self.cameras, self.optional_cameras
            )
            text = "\n".join(
                [
                    f"Phase: {phase}",
                    f"Expectation: {expectation}",
                    f"Arm now: {describe_arm(observation.arm)}",
                ]
            )
            images = [(frame.camera, frame.jpeg) for frame in observation.frames]
            frame_age = observation.frame_age_seconds(time.time())
            async with asyncio.timeout(self.timeout_seconds):
                reply = await self.model.complete(self.system, text, images)
            decision = FastDecision.model_validate_json(reply)
        except TimeoutError:
            failure = f"timed out after {self.timeout_seconds:g} s"
        except ValidationError as error:
            failure = f"reply did not match the schema: {error.errors()[0]['msg']}"
        except ObservationUnavailable as error:
            failure = f"no observation: {error}"
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        if decision is None:
            decision = decision_after_failure(phase, failure or "no reply")
        self.ticks.append(
            {
                "phase": phase,
                "expectation": expectation,
                "frame_age_seconds": None if frame_age is None else round(frame_age, 3),
                "seconds": round(time.monotonic() - started, 3),
                "decision": decision.decision,
                "reason": decision.reason,
                "failure": failure,
            }
        )
        self.announce(
            f"[fast] {phase}: {decision.decision} ({time.monotonic() - started:.1f} s)"
            + (f" {decision.reason}" if decision.reason else "")
        )
        return decision

    @asynccontextmanager
    async def watching(self, phase: Phase, expectation: str) -> AsyncGenerator[None]:
        """Watch the moves made inside this block; stop the arm and raise MotionRefused
        with the fast model's reason when it answers anything but continue."""
        stopped: list[str] = []

        async def watch() -> None:
            while True:
                started = time.monotonic()
                decision = await self.tick(phase, expectation)
                if decision.decision != "continue":
                    stopped.append(f"{decision.decision}: {decision.reason}")
                    await self.stop()
                    return
                await asyncio.sleep(
                    max(0.0, TICK_FLOOR_SECONDS - (time.monotonic() - started))
                )

        watcher = asyncio.create_task(watch())
        try:
            yield
        except MotionRefused as refusal:
            if stopped:
                raise MotionRefused(
                    f"the fast model stopped the {phase} move ({stopped[0]})"
                ) from refusal
            raise
        finally:
            if not watcher.done():
                watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        if stopped:
            raise MotionRefused(f"the fast model stopped the {phase} move ({stopped[0]})")
