import asyncio
import json
import math
import os
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from base64 import b64decode, b64encode
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, cast
from uuid import uuid4

from cyclopts import App, Parameter
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from hebbian_rua import (
    HttpError,
    SequenceExecution,
    StationClient,
    angular_degrees,
    joint_radians,
    position_metres,
)
from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceGripper,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequencePoseMovement,
    ActionSequenceRecord,
    ActionSequenceRequest,
    ActionSequenceRunning,
    ActionSequenceStep,
    ActionSequenceStopped,
    AdmissionFailure,
    ArmMode,
    ArmState,
    ExecutionAuthorityLost,
    ExecutionCanceled,
    GraspOrientation,
    NamedApproach,
    ObservationAnswer1,
    ObservationRequest,
    PreparationFailure,
    PreviewRefused,
    ProgramContinuation,
    ProgramRejected,
    QuaternionOrientation,
    RecordedMove,
    RejectionReason,
    RuntimeFailure,
    StationState,
    UncertainAdmission,
)
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import LeaseHeldElsewhere, LeaseLost

type Provider = Literal["openai", "anthropic", "gemini"]


@contextmanager
def agent_tracer_provider() -> Generator[trace.TracerProvider]:
    # WHY: Spans leave the process only when an OTLP endpoint is configured.
    if not (
        os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    ):
        yield trace.NoOpTracerProvider()
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(
        resource=Resource.create(
            {"service.name": os.environ.get("OTEL_SERVICE_NAME", "object-scanner")}
        )
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    try:
        yield provider
    finally:
        provider.shutdown()


@contextmanager
def agent_span(
    tracer: trace.Tracer, name: str, attributes: Mapping[str, str | int]
) -> Generator[trace.Span]:
    with tracer.start_as_current_span(
        name, attributes=attributes, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except BaseException:
            span.set_status(trace.StatusCode.ERROR)
            raise


def configured_api_key(provider: Provider, environment: Mapping[str, str]) -> str | None:
    key = environment.get(f"{provider.upper()}_API_KEY")
    if key and key.strip():
        return key
    google = environment.get("GOOGLE_API_KEY")
    return google if provider == "gemini" and google and google.strip() else None


if TYPE_CHECKING:
    from anthropic import AsyncAnthropic
    from google.genai.client import AsyncClient
    from openai import AsyncOpenAI

CLI_HELP = """Run a slow planning model and a fast correcting model on one arm.

The slow model writes a multi-step plan as an RUA action sequence. The fast
model watches camera frames and arm state while the plan runs and answers
continue, stop, correct or replan on every tick. Approach and contact steps are
slowed so the measured fast-loop latency fits inside --allowed-drift-mm.

Set a key for each provider you select (OPENAI_API_KEY, ANTHROPIC_API_KEY or
GEMINI_API_KEY). The fast model improves task quality. The station's own
protective checks remain the safety net, so supervise a real arm.
"""

type Phase = Literal["transit", "approach", "contact", "retreat"]
type EffortChoice = Literal["default", "minimal", "low", "medium", "high"]

SUPERVISED_PHASES = frozenset({"approach", "contact"})
MAX_PLAN_STEPS = 16
# CONSTRAINT: The station refuses a minimum duration on a move without joint travel.
MINIMUM_TIMED_TRAVEL_METRES = 0.001
STALE_REVISION_RETRIES = 3
TICK_HISTORY = 32
CALIBRATION_TIMEOUT_SECONDS = 30.0
REACH_SNAP_METRES = 0.015
# WHY: A tick that takes this many times the measured inference has stalled.
FAST_TIMEOUT_FACTOR = 2.5

command_line = App(help=CLI_HELP, version_flags=())


class PoseGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["pose"]
    position_mm: list[float] = Field(
        description="Tool position [x, y, z] in millimetres in the station world frame."
    )
    approach: Literal["down", "forward", "keep"] = Field(
        description="Direction the jaws point. keep holds the current tool orientation."
    )
    jaw_yaw_degrees: float = Field(
        description="Jaw yaw in degrees for down or forward. Ignored for keep."
    )

    @model_validator(mode="after")
    def has_three_coordinates(self) -> "PoseGoal":
        if len(self.position_mm) != 3:
            raise ValueError("position_mm needs three coordinates")
        return self


class JointsGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["joints"]
    joints_degrees: list[float] = Field(
        description="One angle in degrees per joint, in the station's joint order."
    )


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    phase: Phase
    expectation: str = Field(
        min_length=1,
        description="One short sentence a camera image can confirm during this step.",
    )
    move: PoseGoal | JointsGoal | None = Field(
        description="Where the arm goes in this step, or null for a gripper-only step."
    )
    gripper_opening: float | None = Field(
        ge=0.0,
        le=1.0,
        description="Gripper opening from 0 (closed) to 1 (open), or null to leave it.",
    )

    @model_validator(mode="after")
    def has_an_action(self) -> "PlanStep":
        if self.move is None and self.gripper_opening is None:
            raise ValueError("A step needs a move, a gripper opening, or both")
        return self


class SlowPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(description="What this plan does, or why there are no steps.")
    task_complete: bool = Field(
        description="True only when the latest images show the task is already done."
    )
    steps: list[PlanStep] = Field(max_length=MAX_PLAN_STEPS)


class FastDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["continue", "stop", "correct", "replan"]
    reason: str = Field(description="Why. Required for stop, correct and replan.")
    offset_mm: list[float] | None = Field(
        description="For correct: [x, y, z] offset in millimetres in the world frame."
    )
    joint_offset_degrees: list[float] | None = Field(
        description="For correct: one offset in degrees per joint instead of offset_mm."
    )

    @property
    def cartesian_offset_mm(self) -> list[float] | None:
        return self.offset_mm if self.offset_mm and any(self.offset_mm) else None

    @property
    def joint_offset(self) -> list[float] | None:
        offset = self.joint_offset_degrees
        return offset if offset and any(offset) else None

    @model_validator(mode="after")
    def offsets_match_the_decision(self) -> "FastDecision":
        offsets = (self.cartesian_offset_mm is not None) + (
            self.joint_offset is not None
        )
        if self.offset_mm is not None and len(self.offset_mm) != 3:
            raise ValueError("offset_mm needs three coordinates")
        if self.decision == "correct" and offsets != 1:
            raise ValueError("correct needs exactly one nonzero offset")
        if self.decision != "correct" and offsets:
            raise ValueError("Only correct carries an offset")
        if self.decision != "continue" and not self.reason.strip():
            raise ValueError(f"{self.decision} needs a reason")
        return self


@dataclass(frozen=True)
class Settings:
    allowed_drift_mm: float = 10.0
    stop_latency_seconds: float = 0.1
    braking_seconds: float = 0.1
    lever_arm_mm: float = 400.0
    transit_speed_degrees: float | None = None
    tick_floor_seconds: float = 0.25
    fast_timeout_seconds: float | None = None
    slow_timeout_seconds: float = 300.0
    max_correction_mm: float = 30.0
    max_correction_degrees: float = 10.0
    max_corrections_per_step: int = 3
    max_replans: int = 3
    max_turns: int = 8
    cancel_deadline_seconds: float = 2.0
    stop_deadline_seconds: float = 6.0
    calibration_ticks: int = 3
    review_ticks: int = 3
    debug_plan_offset_mm: tuple[float, float, float] | None = None
    people_expected: bool = False


@dataclass(frozen=True)
class LatencyBudget:
    frame_age_seconds: float
    inference_seconds: float
    stop_latency_seconds: float
    braking_seconds: float

    @property
    def cycle_seconds(self) -> float:
        return self.frame_age_seconds + self.inference_seconds

    @property
    def reaction_seconds(self) -> float:
        return self.cycle_seconds + self.stop_latency_seconds + self.braking_seconds


@dataclass(frozen=True)
class MotionLimits:
    max_tool_speed: float | None
    max_joint_speed: float | None


def phase_motion_limits(
    phase: Phase,
    budget: LatencyBudget,
    settings: Settings,
    profile_max_joint_speed: float,
) -> MotionLimits:
    if phase not in SUPERVISED_PHASES:
        if settings.transit_speed_degrees is None:
            return MotionLimits(None, None)
        cap = math.radians(settings.transit_speed_degrees)
        return MotionLimits(None, min(cap, profile_max_joint_speed))
    # WHY: The arm may drift this far while one frame ages, the fast model
    # answers, the stop reaches the controller and the arm brakes.
    tool_speed = settings.allowed_drift_mm / 1000 / budget.reaction_seconds
    # CONSTRAINT: A joint turning at this speed moves a tool one lever arm away
    # at the tool speed. Several joints can add up, so at_seconds also bounds
    # the average tool speed of pose moves.
    joint_speed = tool_speed / (settings.lever_arm_mm / 1000)
    return MotionLimits(tool_speed, min(joint_speed, profile_max_joint_speed))


@dataclass(frozen=True)
class ResolvedStep:
    phase: Phase
    expectation: str
    goal: ActionSequencePoseMovement | ActionSequenceJointsMovement | None
    gripper_opening: float | None


def resolve_plan(
    plan: SlowPlan, tool_quaternion: Sequence[float] | None
) -> list[ResolvedStep]:
    steps: list[ResolvedStep] = []
    for step in plan.steps:
        goal: ActionSequencePoseMovement | ActionSequenceJointsMovement | None = None
        if isinstance(step.move, PoseGoal):
            if step.move.approach != "keep":
                orientation: GraspOrientation | QuaternionOrientation = (
                    GraspOrientation(
                        approach=NamedApproach(step.move.approach),
                        jaw_yaw_radians=math.radians(step.move.jaw_yaw_degrees),
                    )
                )
            elif tool_quaternion is not None:
                orientation = QuaternionOrientation(quaternion=list(tool_quaternion))
            else:
                raise ValueError("approach keep needs a measured tool orientation")
            goal = ActionSequencePoseMovement(
                position=position_metres(step.move.position_mm, unit="mm"),
                orientation=orientation,
            )
        elif isinstance(step.move, JointsGoal):
            goal = ActionSequenceJointsMovement(
                joints=joint_radians(step.move.joints_degrees, unit="deg")
            )
        steps.append(
            ResolvedStep(step.phase, step.expectation, goal, step.gripper_opening)
        )
    return steps


def sequence_steps(
    steps: Sequence[ResolvedStep],
    arm: str,
    start_position: Sequence[float] | None,
    budget: LatencyBudget,
    settings: Settings,
    profile_max_joint_speed: float,
) -> list[ActionSequenceStep]:
    sequence: list[ActionSequenceStep] = []
    position = start_position
    for step in steps:
        if step.goal is None:
            if step.gripper_opening is None:
                raise ValueError("A step needs a move, a gripper opening, or both")
            sequence.append(
                ActionSequenceStep(
                    arms={
                        arm: ActionSequenceGripper(gripper_opening=step.gripper_opening)
                    }
                )
            )
            continue
        limits = phase_motion_limits(
            step.phase, budget, settings, profile_max_joint_speed
        )
        at_seconds = None
        if isinstance(step.goal, ActionSequencePoseMovement):
            if limits.max_tool_speed is not None and position is not None:
                distance = math.dist(position, step.goal.position)
                if distance >= MINIMUM_TIMED_TRAVEL_METRES:
                    # WHY: Even a short supervised move lasts long enough for the
                    # fast loop to look at it once.
                    at_seconds = max(
                        distance / limits.max_tool_speed,
                        budget.cycle_seconds + settings.tick_floor_seconds,
                    )
            position = step.goal.position
        else:
            position = None
        sequence.append(
            ActionSequenceStep(
                arms={
                    arm: ActionSequenceMove(
                        goal=step.goal,
                        gripper_opening=step.gripper_opening,
                        max_joint_speed=limits.max_joint_speed,
                        at_seconds=at_seconds,
                    )
                }
            )
        )
    return sequence


@dataclass(frozen=True)
class BoundedOffset:
    values: tuple[float, ...]
    clamped: bool


def bounded_cartesian_offset(
    offset_mm: Sequence[float], maximum_mm: float
) -> BoundedOffset:
    length = math.hypot(*offset_mm)
    if length <= maximum_mm:
        return BoundedOffset(tuple(offset_mm), False)
    return BoundedOffset(
        tuple(value * maximum_mm / length for value in offset_mm), True
    )


def bounded_joint_offset(
    offset_degrees: Sequence[float], maximum_degrees: float
) -> BoundedOffset:
    values = tuple(
        max(-maximum_degrees, min(maximum_degrees, value)) for value in offset_degrees
    )
    return BoundedOffset(values, values != tuple(offset_degrees))


def group_end(steps: Sequence[ResolvedStep], index: int) -> int:
    for later in range(index + 1, len(steps)):
        if steps[later].phase == "transit":
            return later
    return len(steps)


def shifted_steps(
    steps: Sequence[ResolvedStep],
    index: int,
    decision: FastDecision,
    settings: Settings,
) -> tuple[list[ResolvedStep], BoundedOffset] | None:
    type Goal = ActionSequencePoseMovement | ActionSequenceJointsMovement
    cartesian = decision.cartesian_offset_mm
    if cartesian is not None:
        offset = bounded_cartesian_offset(cartesian, settings.max_correction_mm)
        delta = position_metres(offset.values, unit="mm")

        def shift(goal: Goal) -> Goal | None:
            if not isinstance(goal, ActionSequencePoseMovement):
                return None
            position = [a + b for a, b in zip(goal.position, delta, strict=True)]
            return goal.model_copy(update={"position": position})
    else:
        offset = bounded_joint_offset(
            decision.joint_offset or (), settings.max_correction_degrees
        )
        delta = joint_radians(offset.values, unit="deg")

        def shift(goal: Goal) -> Goal | None:
            if not isinstance(goal, ActionSequenceJointsMovement) or len(
                goal.joints
            ) != len(delta):
                return None
            joints = [a + b for a, b in zip(goal.joints, delta, strict=True)]
            return goal.model_copy(update={"joints": joints})

    # WHY: The steps up to the next transit refer to the same object, so they
    # move with the corrected target.
    shifted = list(steps)
    for position in range(index, group_end(steps, index)):
        goal = steps[position].goal
        if goal is None and position != index:
            continue
        moved = shift(goal) if goal is not None else None
        if moved is None:
            return None
        shifted[position] = replace(steps[position], goal=moved)
    return shifted, offset


UNSUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "title",
        "default",
        "discriminator",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
    }
)
FAST_MAX_OUTPUT_TOKENS = 2048
SLOW_MAX_OUTPUT_TOKENS = 16000


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    # CONSTRAINT: Provider structured-output modes accept a closed subset of JSON
    # Schema: every object lists all of its properties as required, allows no
    # others, and references are inlined. Pydantic still enforces the bounds.
    schema = model.model_json_schema()
    definitions: dict[str, object] = schema.pop("$defs", {})

    def closed(node: object) -> object:
        if isinstance(node, list):
            return [closed(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            definition = definitions[str(node["$ref"]).rpartition("/")[2]]
            siblings = {key: value for key, value in node.items() if key != "$ref"}
            return closed({**cast(dict[str, object], definition), **siblings})
        result: dict[str, object] = {}
        for key, value in node.items():
            if key in UNSUPPORTED_SCHEMA_KEYWORDS:
                continue
            if key == "properties":
                result[key] = {name: closed(child) for name, child in value.items()}
            elif key == "const":
                result["enum"] = [value]
            else:
                result[key] = closed(value)
        if result.get("type") == "object":
            properties = cast(dict[str, object], result.get("properties", {}))
            result["additionalProperties"] = False
            result["required"] = list(properties)
        return result

    return cast(dict[str, Any], closed(schema))


class ModelFailure(Exception):
    pass


type LabelledImage = tuple[str, bytes]
type Effort = Literal["minimal", "low", "medium", "high"]


class JsonModel(Protocol):
    async def complete(
        self, system: str, text: str, images: Sequence[LabelledImage]
    ) -> str: ...


def reply_text(text: str | None) -> str:
    if not text:
        raise ModelFailure("The model returned no text")
    return text


class ProviderJsonModel(ABC):
    def __init__(
        self, model: str, schema: type[BaseModel], effort: Effort | None
    ) -> None:
        self.model = model
        self.schema = strict_schema(schema)
        self.schema_name = schema.__name__
        self.effort = effort
        self.constrained = True

    @abstractmethod
    async def request(
        self,
        system: str,
        text: str,
        images: Sequence[LabelledImage],
        *,
        constrained: bool,
    ) -> str: ...

    @abstractmethod
    def rejected_request(self, error: Exception) -> bool: ...

    async def complete(
        self, system: str, text: str, images: Sequence[LabelledImage]
    ) -> str:
        if self.constrained:
            try:
                return await self.request(system, text, images, constrained=True)
            except Exception as error:
                if not self.rejected_request(error):
                    raise
                # CONSTRAINT: Some models refuse schema-constrained output. The
                # prompt still carries the schema and the caller validates replies.
                self.constrained = False
                print(
                    f"{self.model} rejected a schema-constrained request ({error}). "
                    "Continuing with the schema in the prompt only.",
                    file=sys.stderr,
                )
        return await self.request(system, text, images, constrained=False)


class OpenAIJsonModel(ProviderJsonModel):
    def __init__(
        self,
        client: "AsyncOpenAI",
        model: str,
        schema: type[BaseModel],
        *,
        effort: Effort | None = None,
    ) -> None:
        super().__init__(model, schema, effort)
        self.client = client

    def rejected_request(self, error: Exception) -> bool:
        from openai import BadRequestError

        return isinstance(error, BadRequestError)

    async def request(
        self,
        system: str,
        text: str,
        images: Sequence[LabelledImage],
        *,
        constrained: bool,
    ) -> str:
        from openai import Omit, omit
        from openai.types.responses import (
            ResponseInputContentParam,
            ResponseTextConfigParam,
        )
        from openai.types.shared_params import Reasoning

        content: list[ResponseInputContentParam] = [
            {"type": "input_text", "text": text}
        ]
        for label, jpeg in images:
            content.append({"type": "input_text", "text": f"Camera: {label}"})
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{b64encode(jpeg).decode()}",
                    "detail": "auto",
                }
            )
        output_format: ResponseTextConfigParam | Omit = omit
        if constrained:
            output_format = {
                "format": {
                    "type": "json_schema",
                    "name": self.schema_name,
                    "schema": self.schema,
                    "strict": True,
                }
            }
        reasoning: Reasoning | Omit = omit
        if self.effort is not None:
            reasoning = {"effort": self.effort}
        response = await self.client.responses.create(
            model=self.model,
            instructions=system,
            input=[{"role": "user", "content": content}],
            text=output_format,
            reasoning=reasoning,
            store=False,
        )
        return reply_text(response.output_text)


class AnthropicJsonModel(ProviderJsonModel):
    def __init__(
        self,
        client: "AsyncAnthropic",
        model: str,
        schema: type[BaseModel],
        *,
        effort: Effort | None = None,
        max_tokens: int = SLOW_MAX_OUTPUT_TOKENS,
    ) -> None:
        super().__init__(model, schema, effort)
        self.client = client
        self.max_tokens = max_tokens

    def rejected_request(self, error: Exception) -> bool:
        from anthropic import BadRequestError

        return isinstance(error, BadRequestError)

    async def request(
        self,
        system: str,
        text: str,
        images: Sequence[LabelledImage],
        *,
        constrained: bool,
    ) -> str:
        from anthropic import omit
        from anthropic.types import ImageBlockParam, OutputConfigParam, TextBlockParam

        content: list[TextBlockParam | ImageBlockParam] = [
            {"type": "text", "text": text}
        ]
        for label, jpeg in images:
            content.append({"type": "text", "text": f"Camera: {label}"})
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64encode(jpeg).decode(),
                    },
                }
            )
        output_config: OutputConfigParam = {}
        if self.effort is not None:
            # CONSTRAINT: Claude's lowest effort level is low.
            output_config["effort"] = "low" if self.effort == "minimal" else self.effort
        if constrained:
            output_config["format"] = {"type": "json_schema", "schema": self.schema}
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config=output_config or omit,
        )
        # CONSTRAINT: A refusal or a truncated reply arrives as a normal response,
        # so the stop reason is checked before the content is read.
        if response.stop_reason == "refusal":
            details = response.stop_details
            explanation = details.explanation if details is not None else None
            raise ModelFailure(
                "The model refused the request"
                + (f": {explanation}" if explanation else "")
            )
        if response.stop_reason == "max_tokens":
            raise ModelFailure("The reply reached the output token limit")
        return reply_text(
            "".join(block.text for block in response.content if block.type == "text")
        )


class GeminiJsonModel(ProviderJsonModel):
    def __init__(
        self,
        client: "AsyncClient",
        model: str,
        schema: type[BaseModel],
        *,
        effort: Effort | None = None,
    ) -> None:
        super().__init__(model, schema, effort)
        self.client = client

    def rejected_request(self, error: Exception) -> bool:
        from google.genai.errors import ClientError

        return isinstance(error, ClientError) and error.code == 400

    async def request(
        self,
        system: str,
        text: str,
        images: Sequence[LabelledImage],
        *,
        constrained: bool,
    ) -> str:
        from google.genai import types

        parts = [types.Part.from_text(text=text)]
        for label, jpeg in images:
            parts.append(types.Part.from_text(text=f"Camera: {label}"))
            parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
        thinking = None
        if self.effort is not None:
            thinking = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(self.effort.upper())
            )
        response = await self.client.models.generate_content(
            model=self.model,
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_json_schema=self.schema if constrained else None,
                thinking_config=thinking,
            ),
        )
        return reply_text(response.text)


async def open_model(
    stack: AsyncExitStack,
    provider: Provider,
    model: str,
    schema: type[BaseModel],
    *,
    effort: Effort | None,
    fast: bool,
    tracer_provider: trace.TracerProvider,
) -> JsonModel:
    # WHY: A hidden retry would hide latency from the tick. The fast loop's
    # failure policy handles a failed request instead.
    match provider:
        case "openai":
            from openai import AsyncOpenAI

            openai_client = await stack.enter_async_context(AsyncOpenAI())
            if fast:
                openai_client = openai_client.with_options(max_retries=0)
            return OpenAIJsonModel(openai_client, model, schema, effort=effort)
        case "anthropic":
            from anthropic import AsyncAnthropic

            anthropic_client = await stack.enter_async_context(
                AsyncAnthropic(
                    open_telemetry={
                        "tracer_provider": tracer_provider,
                        "propagation": False,
                        "traces": {"content_mode": "metadata_only"},
                    }
                )
            )
            if fast:
                anthropic_client = anthropic_client.with_options(max_retries=0)
            return AnthropicJsonModel(
                anthropic_client,
                model,
                schema,
                effort=effort,
                max_tokens=FAST_MAX_OUTPUT_TOKENS if fast else SLOW_MAX_OUTPUT_TOKENS,
            )
        case "gemini":
            from google import genai

            gemini_client = await stack.enter_async_context(genai.Client().aio)
            return GeminiJsonModel(gemini_client, model, schema, effort=effort)


SLOW_SYSTEM_PROMPT = """\
You plan the motion of one robot arm. A second, faster model watches camera \
frames while your plan runs. It can stop the arm, shift a target by a few \
centimetres, or ask you for a new plan.

Reply with one JSON object that matches this schema and nothing else:
{schema}

Planning rules:
- Positions are tool positions in millimetres in the station world frame. Angles \
are in degrees. Gripper opening runs from 0 (closed) to 1 (open).
- Each step holds one move, one gripper opening, or both. With both, the gripper \
starts moving when the move starts.
- Label every step with a phase. transit: travel through free space, away from \
objects. approach: the last move toward an object, where alignment matters. \
contact: touching, grasping or releasing. retreat: backing away after contact.
- approach and contact moves run at about {tool_speed_mm:.0f} mm/s so the fast \
model can react. Keep them to a few centimetres and put long travel in transit \
steps. End a transit a few centimetres short of the object. Turn the gripper to \
its final orientation in a transit step, because joint speeds are capped too.
- Write each expectation as one short sentence the fast model can confirm in a \
camera image while that step runs, such as "Gripper is centred above the red \
block, about 5 cm above it".
- Plan only what the images and arm state support. If you cannot see the target, \
plan a transit that gives the cameras a better view and stop there.
- A wrist camera sits above the gripper and looks along the fingers, which enter \
its image from the bottom edge. An object is in the grasp only when it lies \
between the fingertips. An object that appears beyond the fingertips, higher in \
the image, is still ahead of the tool: move the tool farther along the direction \
the fingers point before closing.
- When the latest images show the task is done, set task_complete to true and \
return no steps. If the task cannot be done, return no steps, leave \
task_complete false and say why in summary.
- After an interruption you receive the fast model's reason, what each step did \
and frames from the sequence. Plan from the arm's current state.

Robot context:
{robot}
"""

FAST_SYSTEM_PROMPT = """\
You supervise one step of a robot arm's motion while it runs. Each request gives \
the step's phase and expectation, the arm state and the newest camera frames. \
Answer in one pass. The arm keeps moving while you answer.

Reply with one JSON object that matches this schema and nothing else:
{schema}

Decisions:
- continue: the step is going as expected, or the arm is still on its way and \
you cannot tell yet.
- correct: the target is slightly off. Give offset_mm as [x, y, z] in the station \
world frame (+X forward, +Y left, +Z up), or joint_offset_degrees with one value \
per joint. The offset moves this step's target and the steps that follow in the \
same approach. It is limited to {max_mm:.0f} mm, or {max_degrees:.0f} degrees \
per joint.
- replan: a small offset cannot meet the expectation, for example because the \
object moved or is not where the plan assumed.
- stop: something unexpected or unsafe is in the workspace. The arm holds \
position and the run ends.

A wrist camera looks along the fingers, which enter its image from the bottom \
edge. An object beyond the fingertips, higher in the image, is not between the \
jaws yet. Near the end of an approach or contact step, if the jaws would close \
short of the object, answer correct with an offset toward it, or replan.

Give a short reason for correct, replan and stop. Leave both offsets null unless \
the decision is correct.
"""

# WHY: On a small, low-force arm with people working around it, a hand in view is
# normal. The operator opts in, and the station's protective checks still apply.
PEOPLE_EXPECTED_NOTE = """
People work right beside this arm. Hands, arms and phones in view, even close to \
the gripper, are expected and are never a reason to stop or replan. Judge only \
whether the step itself is going as expected.
"""


def millimetres(position: Sequence[float]) -> list[float]:
    return [round(value * 1000, 1) for value in position]


def degrees(joints: Sequence[float]) -> list[float]:
    return [round(angular_degrees(value, unit="rad"), 1) for value in joints]


def describe_arm(arm: ArmState) -> str:
    parts = [f"mode {arm.mode.value}"]
    if arm.tool is not None:
        parts.append(f"tool at {millimetres(arm.tool.position)} mm")
    if arm.gripper_opening is not None:
        parts.append(f"gripper opening {arm.gripper_opening:.2f}")
    if arm.measured_joints:
        parts.append(f"joints {degrees(arm.measured_joints)} degrees")
    return "; ".join(parts)


def describe_target(step: ResolvedStep) -> str:
    parts: list[str] = []
    if isinstance(step.goal, ActionSequencePoseMovement):
        parts.append(f"tool to {millimetres(step.goal.position)} mm")
    elif isinstance(step.goal, ActionSequenceJointsMovement):
        parts.append(f"joints to {degrees(step.goal.joints)} degrees")
    if step.gripper_opening is not None:
        parts.append(f"gripper opening to {step.gripper_opening:.2f}")
    return ", ".join(parts) or "hold still"


def describe_robot(state: StationState) -> str:
    lines = [state.description or "No station description is configured."]
    if state.joint_names:
        lines.append(f"Joint order: {', '.join(state.joint_names)}.")
    if state.surface_guard is not None:
        height = state.surface_guard.surface_height_meters * 1000
        lines.append(
            f"The station keeps the tool above the surface at z={height:g} mm."
        )
    return "\n".join(lines)


def describe_budget(
    budget: LatencyBudget, settings: Settings, profile_max_joint_speed: float
) -> str:
    limits = phase_motion_limits("approach", budget, settings, profile_max_joint_speed)
    if limits.max_tool_speed is None or limits.max_joint_speed is None:
        raise ValueError("Approach moves are always limited")
    return "\n".join(
        [
            f"Fast loop ({settings.calibration_ticks} dry-run ticks): frame age "
            f"{budget.frame_age_seconds:.2f} s + inference "
            f"{budget.inference_seconds:.2f} s = {budget.cycle_seconds:.2f} s per cycle",
            f"Reaction budget: cycle {budget.cycle_seconds:.2f} s + stop latency "
            f"{budget.stop_latency_seconds:.2f} s + braking "
            f"{budget.braking_seconds:.2f} s = {budget.reaction_seconds:.2f} s",
            f"Allowed drift {settings.allowed_drift_mm:g} mm -> approach and contact: "
            f"tool speed <= {limits.max_tool_speed * 1000:.1f} mm/s, joint speed <= "
            f"{angular_degrees(limits.max_joint_speed, unit='rad'):.1f} deg/s",
            "Transit and retreat: arm profile default "
            f"({angular_degrees(profile_max_joint_speed, unit='rad'):.0f} deg/s)"
            if settings.transit_speed_degrees is None
            else "Transit and retreat: joint speed <= "
            f"{settings.transit_speed_degrees:g} deg/s",
        ]
    )


@dataclass(frozen=True)
class Frame:
    camera: str
    jpeg: bytes
    captured_unix_seconds: float
    timestamp_source: Literal["camera", "retrieved"]


@dataclass(frozen=True)
class Observation:
    state: StationState
    arm: ArmState
    frames: tuple[Frame, ...]
    missing_cameras: tuple[str, ...]

    def frame_age_seconds(self, now: float) -> float | None:
        if not self.frames:
            return None
        return now - min(frame.captured_unix_seconds for frame in self.frames)


class ObservationUnavailable(Exception):
    pass


class CalibrationError(Exception):
    pass


class CancellationUnconfirmed(Exception):
    pass


async def capture_observation(
    station: StationClient,
    arm: str,
    cameras: Sequence[str],
    optional_cameras: Sequence[str],
) -> Observation:
    answer = (
        await station.capture_observation(
            ObservationRequest(
                arms=[arm],
                required_cameras=list(cameras),
                optional_cameras=list(optional_cameras),
            )
        )
    ).root
    if not isinstance(answer, ObservationAnswer1):
        raise ObservationUnavailable(
            json.dumps(answer.model_dump(mode="json"), sort_keys=True)
        )
    arm_state = next((entry for entry in answer.state.arms if entry.arm == arm), None)
    if arm_state is None:
        raise ObservationUnavailable(f"The station has no arm {arm}")
    frames: list[Frame] = []
    for name in (*cameras, *optional_cameras):
        frame = answer.cameras.get(name)
        if frame is None:
            continue
        # INVARIANT: A frame is at least as old as the start of its retrieval.
        captured, source = frame.retrieved_between_unix_seconds[0], "retrieved"
        if frame.captured_at_unix_ns:
            captured, source = int(frame.captured_at_unix_ns) / 1_000_000_000, "camera"
        frames.append(
            Frame(name, b64decode(frame.jpeg_base64, validate=True), captured, source)
        )
    return Observation(
        answer.state,
        arm_state,
        tuple(frames),
        tuple(answer.missing_optional_cameras),
    )


class RunLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        self.started = time.monotonic()

    def write(self, event: str, **fields: object) -> None:
        record = {
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "elapsed_seconds": round(time.monotonic() - self.started, 3),
            "event": event,
            **fields,
        }
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


@dataclass(frozen=True)
class RunResult:
    status: Literal["completed", "stopped", "gave_up", "failed"]
    detail: str


@dataclass(frozen=True)
class Tick:
    step: int
    phase: Phase
    decision: FastDecision
    frame_age_seconds: float | None
    inference_seconds: float
    failure: str | None
    observation: Observation


@dataclass(frozen=True)
class PlanOutcome:
    kind: Literal["completed", "replan", "stopped", "failed"]
    detail: str
    report: tuple[str, ...]
    review: tuple[LabelledImage, ...]


@dataclass(frozen=True)
class Planned:
    steps: tuple[ResolvedStep, ...]
    source: ActionSequenceRequest
    compilation_id: str


DRY_RUN_STEP = ResolvedStep(
    "transit",
    "The arm holds still before the task starts. Nothing in view is moving.",
    None,
    None,
)


def decision_after_failure(phase: Phase, failure: str) -> FastDecision:
    # ROBOT-SAFETY: Near an object an unsupervised move is stopped. In free
    # space a missed tick is tolerated because the next one follows shortly.
    return FastDecision(
        decision="stop" if phase in SUPERVISED_PHASES else "continue",
        reason=f"Fast model failed: {failure}",
        offset_mm=None,
        joint_offset_degrees=None,
    )


def fast_request(
    step: ResolvedStep,
    step_index: int,
    step_count: int,
    observation: Observation,
    corrections_used: int,
    settings: Settings,
) -> str:
    return "\n".join(
        [
            f"Step {step_index + 1} of {step_count}, phase: {step.phase}",
            f"Expectation: {step.expectation}",
            f"Target: {describe_target(step)}",
            f"Arm now: {describe_arm(observation.arm)}",
            f"Corrections used on this step: {corrections_used} of "
            f"{settings.max_corrections_per_step}",
        ]
    )


def slow_request(
    task: str,
    turn: int,
    settings: Settings,
    observation: Observation,
    feedback: PlanOutcome | None,
    problem: str | None,
) -> str:
    lines = [f"Task: {task}", f"Planning turn {turn} of {settings.max_turns}."]
    if feedback is not None and feedback.kind == "completed":
        lines.append(
            "Your last plan completed. Check the images: report the task complete "
            "or plan the next steps."
        )
        lines.extend(feedback.report)
    elif feedback is not None:
        lines.append(f"Your last plan was interrupted: {feedback.detail}")
        lines.extend(feedback.report)
        if feedback.review:
            lines.append(
                "Frames from the interrupted sequence come first, then the "
                "current view."
            )
    if problem is not None:
        lines.append(problem)
    lines.append(f"Arm now: {describe_arm(observation.arm)}")
    if observation.missing_cameras:
        lines.append(f"Unavailable cameras: {', '.join(observation.missing_cameras)}")
    return "\n".join(lines)


class FastSlowAgent:
    def __init__(
        self,
        station: StationClient,
        lease: Lease | None,
        arm: str,
        cameras: Sequence[str],
        *,
        optional_cameras: Sequence[str] = (),
        slow: JsonModel,
        fast: JsonModel,
        settings: Settings,
        log: RunLog,
        budget: LatencyBudget | None = None,
        tracer: trace.Tracer | None = None,
        announce: Callable[[str], None] | None = None,
    ) -> None:
        self.station = station
        self.lease = lease
        self.arm = arm
        self.cameras = list(cameras)
        self.optional_cameras = list(optional_cameras)
        self.slow = slow
        self.fast = fast
        self.settings = settings
        self.log = log
        self.budget = budget
        self.tracer = tracer or trace.NoOpTracerProvider().get_tracer("hebbian.agent")
        self.announce = announce or (lambda _line: None)
        self.profile_max_joint_speed = math.inf
        self.fast_timeout_seconds = settings.fast_timeout_seconds or (
            CALIBRATION_TIMEOUT_SECONDS
            if budget is None
            else max(2.0, FAST_TIMEOUT_FACTOR * budget.inference_seconds)
        )
        self.fault_pending = settings.debug_plan_offset_mm is not None
        self.latest_record: ActionSequenceRecord | None = None
        self.tracker: asyncio.Task[None] | None = None
        self.fast_system = FAST_SYSTEM_PROMPT.format(
            schema=json.dumps(strict_schema(FastDecision)),
            max_mm=settings.max_correction_mm,
            max_degrees=settings.max_correction_degrees,
        ) + (PEOPLE_EXPECTED_NOTE if settings.people_expected else "")

    async def observe(self) -> Observation:
        observation = await capture_observation(
            self.station, self.arm, self.cameras, self.optional_cameras
        )
        self.profile_max_joint_speed = observation.state.max_joint_speed
        return observation

    def held_lease(self) -> Lease:
        if self.lease is None:
            raise RuntimeError("Motion needs the control lease")
        return self.lease

    def latency_budget(self) -> LatencyBudget:
        if self.budget is None:
            raise CalibrationError("Measure the fast loop before planning motion")
        return self.budget

    async def decide(
        self,
        step: ResolvedStep,
        step_index: int,
        step_count: int,
        observation: Observation,
        corrections_used: int,
    ) -> Tick:
        text = fast_request(
            step, step_index, step_count, observation, corrections_used, self.settings
        )
        images = [(frame.camera, frame.jpeg) for frame in observation.frames]
        failure: str | None = None
        decision: FastDecision | None = None
        with agent_span(
            self.tracer,
            "fast tick",
            {"hebbian.step": step_index, "hebbian.phase": step.phase},
        ) as span:
            # INVARIANT: Frame age runs from capture to the model request.
            frame_age = observation.frame_age_seconds(time.time())
            started = time.monotonic()
            try:
                async with asyncio.timeout(self.fast_timeout_seconds):
                    reply = await self.fast.complete(self.fast_system, text, images)
                decision = FastDecision.model_validate_json(reply)
            except TimeoutError:
                failure = f"timed out after {self.fast_timeout_seconds:.3g} s"
            except ValidationError as error:
                failure = f"reply did not match the schema: {error.errors()[0]['msg']}"
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
            inference = time.monotonic() - started
            if decision is None:
                decision = decision_after_failure(step.phase, failure or "no reply")
                span.set_status(trace.StatusCode.ERROR)
            span.set_attribute("hebbian.decision", decision.decision)
        return Tick(
            step_index,
            step.phase,
            decision,
            frame_age,
            inference,
            failure,
            observation,
        )

    async def calibrate(self) -> LatencyBudget:
        settings = self.settings
        frame_ages: list[float] = []
        inferences: list[float] = []
        for _ in range(settings.calibration_ticks):
            started = time.monotonic()
            tick = await self.decide(DRY_RUN_STEP, 0, 1, await self.observe(), 0)
            if tick.failure is not None:
                raise CalibrationError(
                    f"The fast model could not answer a dry-run tick: {tick.failure}"
                )
            frame_ages.append(tick.frame_age_seconds or 0.0)
            inferences.append(tick.inference_seconds)
            await asyncio.sleep(
                max(0.0, settings.tick_floor_seconds - (time.monotonic() - started))
            )
        self.budget = LatencyBudget(
            median(frame_ages),
            median(inferences),
            settings.stop_latency_seconds,
            settings.braking_seconds,
        )
        if settings.fast_timeout_seconds is None:
            self.fast_timeout_seconds = max(2.0, FAST_TIMEOUT_FACTOR * max(inferences))
        limits = phase_motion_limits(
            "approach", self.budget, settings, self.profile_max_joint_speed
        )
        self.log.write(
            "latency_budget",
            frame_age_seconds=round(self.budget.frame_age_seconds, 3),
            inference_seconds=round(self.budget.inference_seconds, 3),
            slowest_inference_seconds=round(max(inferences), 3),
            fast_timeout_seconds=round(self.fast_timeout_seconds, 3),
            stop_latency_seconds=settings.stop_latency_seconds,
            braking_seconds=settings.braking_seconds,
            reaction_seconds=round(self.budget.reaction_seconds, 3),
            allowed_drift_mm=settings.allowed_drift_mm,
            max_tool_speed=limits.max_tool_speed,
            max_joint_speed=limits.max_joint_speed,
        )
        return self.budget

    async def track_sequences(self) -> None:
        async for record in self.station.action_sequence_updates():
            if record is not None:
                self.latest_record = record

    def tracked_record(self, execution_id: str) -> ActionSequenceRecord | None:
        record = self.latest_record
        if self.tracker is None or self.tracker.done():
            return None
        return record if record is not None and record.id == execution_id else None

    async def run(self, task: str) -> RunResult:
        if self.budget is None:
            await self.calibrate()
        self.tracker = asyncio.create_task(self.track_sequences())
        try:
            result = await self.plan_and_execute(task)
        except LeaseLost:
            result = RunResult("failed", "The control lease was lost")
        finally:
            self.tracker.cancel()
            await asyncio.gather(self.tracker, return_exceptions=True)
        self.log.write("run_finished", status=result.status, detail=result.detail)
        return result

    async def plan_and_execute(self, task: str) -> RunResult:
        settings = self.settings
        feedback: PlanOutcome | None = None
        replans = 0
        for turn in range(1, settings.max_turns + 1):
            observation = await self.observe()
            planned = await self.plan(task, turn, observation, feedback)
            if isinstance(planned, RunResult):
                return planned
            outcome = await PlanRun(self, planned, observation).run()
            self.log.write(
                "plan_finished", turn=turn, outcome=outcome.kind, detail=outcome.detail
            )
            if outcome.kind in ("stopped", "failed"):
                return RunResult(outcome.kind, outcome.detail)
            if outcome.kind == "replan":
                replans += 1
                if replans > settings.max_replans:
                    return RunResult(
                        "gave_up",
                        f"The limit of {settings.max_replans} replans was reached. "
                        f"Last reason: {outcome.detail}",
                    )
            feedback = outcome
        return RunResult(
            "gave_up",
            f"The task was not reported complete within {settings.max_turns} "
            "planning turns",
        )

    async def reach_problem(self, steps: list[ResolvedStep]) -> str | None:
        arm = self.station.arm(self.arm)
        for index, step in enumerate(steps):
            goal = step.goal
            if not isinstance(goal, ActionSequencePoseMovement):
                continue
            orientations: list[GraspOrientation | QuaternionOrientation | None] = [
                goal.orientation
            ]
            if isinstance(goal.orientation, GraspOrientation):
                # CONSTRAINT: Jaw yaw plus 180 degrees closes along the same
                # line and often clears the wrist-roll limit.
                flipped = (goal.orientation.jaw_yaw_radians + math.pi) % math.tau
                orientations.append(
                    goal.orientation.model_copy(update={"jaw_yaw_radians": flipped})
                )
            # WHY: A five-joint arm rarely reaches a pose exactly. The position
            # decides whether the gripper meets the object, so the solver may
            # pick the orientation before the position gives way.
            orientations.append(None)
            reason = "it is out of reach"
            fitted: ActionSequencePoseMovement | None = None
            note = ""
            shortfall = math.inf
            for orientation in orientations:
                projection = await arm.preview_pose(goal.position, orientation)
                if isinstance(projection, PreviewRefused):
                    # WHY: Without a preview the station still checks each step.
                    return None
                outcome = projection.outcome
                pose = getattr(outcome, "pose", None)
                if getattr(outcome, "within_tolerance", False):
                    shortfall = 0.0
                    if orientation is goal.orientation:
                        fitted = goal
                    elif orientation is not None:
                        fitted = goal.model_copy(update={"orientation": orientation})
                        note = "jaw yaw turned 180 degrees to stay in reach"
                    elif pose is not None:
                        fitted = ActionSequencePoseMovement(
                            position=goal.position,
                            orientation=QuaternionOrientation(
                                quaternion=pose.quaternion
                            ),
                        )
                        note = "orientation left to the station to keep the position"
                    break
                reason = getattr(outcome, "reason", None) or reason
                if pose is not None and pose.position_error_meters < shortfall:
                    shortfall = pose.position_error_meters
                    fitted = ActionSequencePoseMovement(
                        position=pose.position,
                        orientation=QuaternionOrientation(quaternion=pose.quaternion),
                    )
                    note = (
                        f"target moved {shortfall * 1000:.0f} mm to the closest "
                        "reachable pose"
                    )
            if fitted is None or shortfall > REACH_SNAP_METRES:
                return (
                    f"The station cannot reach the target of step {index + 1} "
                    f"({describe_target(step)}): {reason}"
                )
            if note:
                steps[index] = replace(step, goal=fitted)
                self.log.write("target_fitted", step=index, note=note)
                self.announce(f"Step {index + 1}: {note}")
        return None

    async def share_orientations(self, steps: list[ResolvedStep]) -> None:
        arm = self.station.arm(self.arm)
        # WHY: A slowed step that also has to turn the gripper crawls at the
        # capped joint speed. The pose step before it takes over its
        # orientation, or it keeps the earlier one, so the slow move only
        # translates.
        poses = [
            index
            for index, step in enumerate(steps)
            if isinstance(step.goal, ActionSequencePoseMovement)
        ]
        for earlier, later in reversed(list(pairwise(poses))):
            first, second = steps[earlier].goal, steps[later].goal
            if (
                steps[later].phase not in SUPERVISED_PHASES
                or not isinstance(first, ActionSequencePoseMovement)
                or not isinstance(second, ActionSequencePoseMovement)
                or first.orientation == second.orientation
            ):
                continue
            for index, goal, orientation in (
                (earlier, first, second.orientation),
                (later, second, first.orientation),
            ):
                projection = await arm.preview_pose(goal.position, orientation)
                if not isinstance(projection, PreviewRefused) and getattr(
                    projection.outcome, "within_tolerance", False
                ):
                    steps[index] = replace(
                        steps[index],
                        goal=goal.model_copy(update={"orientation": orientation}),
                    )
                    self.announce(
                        f"Steps {earlier + 1} and {later + 1} share one gripper "
                        "orientation"
                    )
                    break

    async def plan(
        self,
        task: str,
        turn: int,
        observation: Observation,
        feedback: PlanOutcome | None,
    ) -> Planned | RunResult:
        settings = self.settings
        budget = self.latency_budget()
        limits = phase_motion_limits(
            "approach", budget, settings, self.profile_max_joint_speed
        )
        system = SLOW_SYSTEM_PROMPT.format(
            schema=json.dumps(strict_schema(SlowPlan)),
            tool_speed_mm=(limits.max_tool_speed or 0.0) * 1000,
            robot=describe_robot(observation.state),
        )
        images = [
            *(feedback.review if feedback is not None else ()),
            *((frame.camera, frame.jpeg) for frame in observation.frames),
        ]
        tool = observation.arm.tool
        problem: str | None = None
        for attempt in (1, 2):
            text = slow_request(task, turn, settings, observation, feedback, problem)
            self.announce(
                f"Planning turn {turn}, attempt {attempt}: slow model working"
            )
            started = time.monotonic()
            with agent_span(
                self.tracer, "slow plan", {"hebbian.turn": turn, "attempt": attempt}
            ):
                try:
                    async with asyncio.timeout(settings.slow_timeout_seconds):
                        reply = await self.slow.complete(system, text, images)
                    plan = SlowPlan.model_validate_json(reply)
                    steps = resolve_plan(plan, tool.quaternion if tool else None)
                except TimeoutError:
                    return RunResult("failed", "The slow model timed out")
                except ValueError as error:
                    problem = f"Your last reply did not match the schema: {error}"
                    self.log.write("plan_rejected", turn=turn, problem=problem)
                    continue
                except ModelFailure as error:
                    return RunResult("failed", f"The slow model failed: {error}")
            self.announce(
                f"Plan after {time.monotonic() - started:.0f} s, {len(steps)} steps: "
                f"{plan.summary}"
            )
            if not steps:
                self.log.write("plan", turn=turn, plan=plan.model_dump(mode="json"))
                return RunResult(
                    "completed" if plan.task_complete else "gave_up", plan.summary
                )
            problem = await self.reach_problem(steps)
            if problem is not None:
                self.announce(problem)
                self.log.write("plan_rejected", turn=turn, problem=problem)
                continue
            await self.share_orientations(steps)
            for number, step in enumerate(steps, start=1):
                self.announce(f"  {number}. {step.phase}: {describe_target(step)}")
            injected = settings.debug_plan_offset_mm if self.fault_pending else None
            if injected is not None:
                delta = position_metres(injected, unit="mm")
                steps = [
                    replace(
                        step,
                        goal=step.goal.model_copy(
                            update={
                                "position": [
                                    a + b
                                    for a, b in zip(
                                        step.goal.position, delta, strict=True
                                    )
                                ]
                            }
                        ),
                    )
                    if isinstance(step.goal, ActionSequencePoseMovement)
                    else step
                    for step in steps
                ]
            source = ActionSequenceRequest(
                steps=sequence_steps(
                    steps,
                    self.arm,
                    tool.position if tool else None,
                    budget,
                    settings,
                    self.profile_max_joint_speed,
                )
            )
            compiled = await self.station.compile_action_sequence(source)
            if isinstance(compiled, ProgramRejected):
                problem = "The station rejected your last plan when compiling it: " + (
                    "; ".join(
                        diagnostic.detail
                        if diagnostic.step is None
                        else f"step {diagnostic.step + 1}: {diagnostic.detail}"
                        for diagnostic in compiled.diagnostics
                    )
                )
                self.log.write("plan_rejected", turn=turn, problem=problem)
                continue
            self.log.write(
                "plan",
                turn=turn,
                plan=plan.model_dump(mode="json"),
                compilation_id=compiled.artifact.compilation_id,
            )
            if injected is not None:
                self.fault_pending = False
                self.log.write("fault_injection", offset_mm=list(injected))
                self.announce(
                    f"Fault injection: shifted this plan's pose targets by {injected} mm"
                )
            return Planned(tuple(steps), source, compiled.artifact.compilation_id)
        return RunResult("gave_up", f"No usable plan after two attempts. {problem}")


class PlanRun:
    def __init__(
        self, agent: FastSlowAgent, planned: Planned, observation: Observation
    ) -> None:
        self.agent = agent
        self.budget = agent.latency_budget()
        self.steps = list(planned.steps)
        self.source = list(planned.source.steps)
        self.compilation_id = planned.compilation_id
        self.revision = observation.arm.revision
        tool = observation.arm.tool
        self.tool_position = tool.position if tool else None
        self.execution: SequenceExecution | None = None
        self.wait_task: asyncio.Task[ActionSequenceRecord] | None = None
        # INVARIANT: next_step is the first plan step the station has not
        # attempted. A continuation may start there and nowhere earlier.
        self.next_step = 0
        self.current_step = 0
        self.corrective_step: int | None = None
        self.interrupted_step: int | None = None
        self.prior_execution_id: str | None = None
        self.corrections: dict[int, int] = {}
        self.stale_retries = 0
        self.history: deque[tuple[int, Observation]] = deque(maxlen=TICK_HISTORY)

    async def run(self) -> PlanOutcome:
        try:
            return await self.start_remaining() or await self.supervise()
        except CancellationUnconfirmed as error:
            return self.outcome("failed", str(error))
        except ObservationUnavailable as error:
            await self.cancel_unsupervised()
            return self.outcome(
                "failed", f"The station could not supply an observation: {error}"
            )
        except BaseException:
            await self.cancel_unsupervised()
            raise
        finally:
            if self.wait_task is not None:
                self.wait_task.cancel()

    async def cancel_unsupervised(self) -> None:
        # ROBOT-SAFETY: The station keeps running a sequence after this process
        # stops watching it, so leaving the loop cancels it. The arm holds.
        if self.execution is None or self.wait_task is None or self.wait_task.done():
            return
        with suppress(Exception):
            await asyncio.shield(self.execution.cancel())

    def running(self) -> tuple[SequenceExecution, asyncio.Task[ActionSequenceRecord]]:
        if self.execution is None or self.wait_task is None:
            raise RuntimeError("No sequence has been started")
        return self.execution, self.wait_task

    async def supervise(self) -> PlanOutcome:
        agent = self.agent
        while True:
            execution, wait_task = self.running()
            if wait_task.done():
                outcome = await self.execution_ended(wait_task.result())
                if outcome is not None:
                    return outcome
                continue
            started = time.monotonic()
            record = agent.tracked_record(execution.id) or await execution.status()
            if not isinstance(record.phase, ActionSequenceRunning):
                # WHY: The sequence already ended, for example on a refused
                # first step. Its final record decides what happens next.
                await wait_task
                continue
            if self.corrective_step is None:
                self.current_step = min(record.phase.step, len(self.steps) - 1)
            observation = await agent.observe()
            self.revision = observation.arm.revision
            problem = self.arm_problem(observation)
            if problem is not None:
                await self.halt()
                return self.outcome("failed", problem)
            self.history.append((self.current_step, observation))
            tick = await agent.decide(
                self.steps[self.current_step],
                self.current_step,
                len(self.steps),
                observation,
                self.corrections.get(self.current_step, 0),
            )
            outcome = await self.apply(tick)
            if outcome is not None:
                return outcome
            await asyncio.sleep(
                max(
                    0.0,
                    agent.settings.tick_floor_seconds - (time.monotonic() - started),
                )
            )

    def arm_problem(self, observation: Observation) -> str | None:
        if self.agent.station.lease_lost.is_set():
            return "The control lease was lost"
        arm = observation.arm
        if arm.mode in (ArmMode.holding, ArmMode.moving):
            return None
        return f"The arm is {arm.mode.value}" + (f": {arm.fault}" if arm.fault else "")

    async def apply(self, tick: Tick) -> PlanOutcome | None:
        decision = tick.decision
        if decision.decision == "continue":
            self.log_tick(tick, action="none", outcome="continued")
            return None
        _, wait_task = self.running()
        if wait_task.done() and not isinstance(
            wait_task.result().phase, ActionSequenceCompleted
        ):
            # WHY: The sequence already ended on a failure of its own, which
            # decides what happens next.
            self.log_tick(tick, action="none", outcome="superseded_by_sequence_end")
            return None
        action = await self.halt()
        if decision.decision == "stop":
            self.log_tick(tick, action=action, outcome="stopped")
            return self.outcome(
                "stopped",
                f"Stopped during step {tick.step + 1} ({tick.phase}): "
                f"{decision.reason}",
            )
        if decision.decision == "replan":
            self.log_tick(tick, action=f"{action}+replan", outcome="replanning")
            return self.outcome("replan", decision.reason)
        return await self.correct(tick, action)

    async def halt(self) -> str:
        execution, wait_task = self.running()
        settings = self.agent.settings
        if wait_task.done():
            self.absorb(wait_task.result())
            return "none"
        action = "cancel"
        try:
            await execution.cancel()
        except HttpError as error:
            # CONSTRAINT: The station answers 404 once the sequence has ended.
            if error.status != 404:
                raise
        # CONSTRAINT: The cancel call returns while the arm is still braking.
        # The arm accepts new work only after the sequence leaves running.
        try:
            record = await asyncio.wait_for(
                asyncio.shield(wait_task), settings.cancel_deadline_seconds
            )
        except TimeoutError:
            action = "cancel+stop_arm"
            await self.agent.held_lease().stop_arm(self.agent.arm)
            try:
                record = await asyncio.wait_for(
                    asyncio.shield(wait_task), settings.stop_deadline_seconds
                )
            except TimeoutError:
                raise CancellationUnconfirmed(
                    "The station did not confirm that the sequence stopped. No "
                    "further motion was sent. Check the arm before continuing."
                ) from None
        self.absorb(record)
        return action

    def absorb(self, record: ActionSequenceRecord) -> None:
        phase = record.phase
        stopped_at = (
            phase.failure.step if isinstance(phase, ActionSequenceStopped) else None
        )
        if self.corrective_step is not None:
            if stopped_at is not None:
                self.interrupted_step = self.corrective_step
            return
        first = record.continuation.next_step if record.continuation else 0
        # CONSTRAINT: The station records an interrupted step as attempted and
        # refuses a continuation that repeats it.
        self.next_step = first + len(record.steps)
        self.prior_execution_id = record.id
        if stopped_at is not None:
            self.current_step = min(stopped_at, len(self.steps) - 1)
            self.interrupted_step = self.current_step
        elif isinstance(phase, ActionSequenceCompleted):
            self.current_step = len(self.steps) - 1

    async def correct(self, tick: Tick, action: str) -> PlanOutcome | None:
        settings = self.agent.settings
        index = self.current_step
        label = f"step {index + 1} ({self.steps[index].phase})"
        used = self.corrections.get(index, 0)
        shifted = (
            None
            if used >= settings.max_corrections_per_step
            else shifted_steps(self.steps, index, tick.decision, settings)
        )
        if shifted is None:
            problem = (
                f"The correction limit of {settings.max_corrections_per_step} was "
                f"reached on {label}"
                if used >= settings.max_corrections_per_step
                else f"The requested offset does not apply to {label}"
            )
            self.log_tick(
                tick, action=f"{action}+replan", outcome="escalated_to_replan"
            )
            return self.outcome(
                "replan", f"{problem}. Last request: {tick.decision.reason}"
            )
        self.steps, offset = shifted
        self.corrections[index] = used + 1
        tool = tick.observation.arm.tool
        if tool is not None:
            self.tool_position = tool.position
        # WHY: A step the station already attempted is redone as new work. One
        # it never attempted can still run from the continuation.
        if self.next_step > index:
            outcome = await self.start_corrective(index)
        else:
            outcome = await self.start_remaining()
        applied = (
            "applied_offset_mm"
            if tick.decision.cartesian_offset_mm is not None
            else "applied_joint_offset_degrees"
        )
        self.log_tick(
            tick,
            action=f"{action}+corrective_sequence",
            outcome="corrected" if outcome is None else outcome.kind,
            clamped=offset.clamped,
            **{applied: [round(value, 3) for value in offset.values]},
        )
        return outcome

    async def execution_ended(self, record: ActionSequenceRecord) -> PlanOutcome | None:
        agent = self.agent
        self.absorb(record)
        phase = record.phase
        if not isinstance(phase, ActionSequenceStopped):
            agent.log.write("execution_finished", execution_id=record.id)
            if self.next_step >= len(self.steps):
                return self.outcome("completed", "All planned steps completed")
            return await self.start_remaining()
        failure = phase.failure
        agent.log.write(
            "execution_stopped",
            execution_id=record.id,
            stage=failure.stage,
            step=failure.step,
            detail=failure.detail,
        )
        if (
            isinstance(failure, AdmissionFailure | PreparationFailure)
            and failure.reason is RejectionReason.stale_revision
            and self.stale_retries < STALE_REVISION_RETRIES
        ):
            # WHY: A stale revision means the arm was interrupted after the
            # last observation, so the answer is to observe again.
            self.stale_retries += 1
            self.revision = (await agent.observe()).arm.revision
            agent.log.write(
                "stale_revision",
                action="observe_again",
                attempt=self.stale_retries,
                revision=self.revision,
            )
            if self.corrective_step is not None:
                return await self.start_corrective(self.corrective_step)
            return await self.start_remaining()
        step = f"Step {failure.step + 1}"
        if isinstance(
            failure, UncertainAdmission | RuntimeFailure | ExecutionAuthorityLost
        ):
            return self.outcome(
                "failed", f"{step} ended at {failure.stage}: {failure.detail}"
            )
        if isinstance(failure, ExecutionCanceled):
            return self.outcome(
                "stopped", f"{step} was cancelled from outside this agent"
            )
        notes: list[str] = []
        for entry in record.steps[-1] if record.steps else []:
            command = entry.record.command
            if isinstance(command, RecordedMove):
                if command.pose_limited is not None:
                    notes.append(command.pose_limited.advice)
                if command.path_limited is not None:
                    notes.append(command.path_limited.reason)
        detail = (
            f"{step} failed at {failure.stage}: {' '.join([failure.detail, *notes])}"
        )
        agent.announce(detail)
        return self.outcome("replan", detail)

    async def start_remaining(self) -> PlanOutcome | None:
        agent = self.agent
        self.corrective_step = None
        first = self.next_step
        previous = self.steps[first - 1].goal if first else None
        start_position = (
            previous.position
            if isinstance(previous, ActionSequencePoseMovement)
            else self.tool_position
            if first == 0
            else None
        )
        # INVARIANT: A continuation keeps the consumed steps exactly as the
        # station already received them.
        steps = [
            *self.source[:first],
            *sequence_steps(
                self.steps[first:],
                agent.arm,
                start_position,
                self.budget,
                agent.settings,
                agent.profile_max_joint_speed,
            ),
        ]
        if steps != self.source:
            compiled = await agent.station.compile_action_sequence(
                ActionSequenceRequest(steps=steps)
            )
            if isinstance(compiled, ProgramRejected):
                return self.outcome("replan", rejected_revision(compiled))
            self.source = steps
            self.compilation_id = compiled.artifact.compilation_id
        continuation = None
        if first and self.prior_execution_id is not None:
            continuation = ProgramContinuation(
                prior_execution_id=self.prior_execution_id, next_step=first
            )
        return await self.start(
            self.compilation_id,
            continuation,
            "continuation" if continuation else "plan",
            first,
        )

    async def start_corrective(self, index: int) -> PlanOutcome | None:
        agent = self.agent
        compiled = await agent.station.compile_action_sequence(
            ActionSequenceRequest(
                steps=sequence_steps(
                    [self.steps[index]],
                    agent.arm,
                    self.tool_position,
                    self.budget,
                    agent.settings,
                    agent.profile_max_joint_speed,
                )
            )
        )
        if isinstance(compiled, ProgramRejected):
            return self.outcome("replan", rejected_revision(compiled))
        self.corrective_step = index
        return await self.start(
            compiled.artifact.compilation_id, None, "corrective", index
        )

    async def start(
        self,
        compilation_id: str,
        continuation: ProgramContinuation | None,
        kind: str,
        first_step: int,
    ) -> PlanOutcome | None:
        agent = self.agent
        self.interrupted_step = None
        with agent_span(
            agent.tracer,
            "execute_tool action_sequence",
            {"gen_ai.tool.name": "action_sequence", "hebbian.sequence.kind": kind},
        ):
            try:
                self.execution = await agent.held_lease().start_compiled_execution(
                    compilation_id,
                    expected_revisions={agent.arm: self.revision},
                    continuation=continuation,
                )
            except HttpError as error:
                # CONSTRAINT: The station answers 409 when it refuses a start,
                # for example while an earlier sequence is still stopping.
                if error.status != 409:
                    raise
                agent.log.write("execution_refused", kind=kind, detail=error.body)
                return self.outcome(
                    "failed", f"The station refused to start the sequence: {error.body}"
                )
        self.wait_task = asyncio.create_task(self.execution.wait())
        self.current_step = first_step
        agent.log.write(
            "execution_started",
            kind=kind,
            execution_id=self.execution.id,
            first_step=first_step,
            step_count=len(self.steps),
        )
        return None

    def log_tick(
        self, tick: Tick, *, action: str, outcome: str, **extra: object
    ) -> None:
        age = tick.frame_age_seconds
        self.agent.log.write(
            "tick",
            execution_id=self.execution.id if self.execution else None,
            step=tick.step,
            phase=tick.phase,
            frame_age_seconds=None if age is None else round(age, 3),
            inference_seconds=round(tick.inference_seconds, 3),
            decision=tick.decision.decision,
            reason=tick.decision.reason,
            failure=tick.failure,
            action=action,
            outcome=outcome,
            **extra,
        )
        self.agent.announce(
            f"step {tick.step + 1}/{len(self.steps)} {tick.phase}: "
            f"{tick.decision.decision} -> {outcome} "
            f"(frame age {age or 0.0:.2f} s, inference {tick.inference_seconds:.2f} s)"
            + (f" {tick.decision.reason}" if tick.decision.reason else "")
        )

    def outcome(
        self, kind: Literal["completed", "replan", "stopped", "failed"], detail: str
    ) -> PlanOutcome:
        report: list[str] = []
        for index, step in enumerate(self.steps):
            if index == self.interrupted_step:
                status = "interrupted"
            elif index < self.next_step:
                status = "completed"
            else:
                status = "not started"
            corrections = self.corrections.get(index, 0)
            corrected = f", corrected {corrections} times" if corrections else ""
            report.append(
                f"Step {index + 1} ({step.phase}): {status}{corrected}. "
                f"Expectation: {step.expectation}"
            )
        return PlanOutcome(
            kind, detail, tuple(report), self.review() if kind == "replan" else ()
        )

    def review(self) -> tuple[LabelledImage, ...]:
        # WHY: The slow model reviews a few of the frames the fast loop saw,
        # spread over the sequence and ending with the newest.
        ticks = list(self.history)
        count = min(self.agent.settings.review_ticks, len(ticks))
        if count == 0:
            return ()
        last = len(ticks) - 1
        chosen = sorted({last - round(pick * last / count) for pick in range(count)})
        return tuple(
            (
                f"{frame.camera} during step {step + 1} ({self.steps[step].phase}) "
                "of the interrupted sequence",
                frame.jpeg,
            )
            for step, observation in (ticks[position] for position in chosen)
            for frame in observation.frames
        )


def rejected_revision(rejected: ProgramRejected) -> str:
    return "The station rejected the revised sequence: " + "; ".join(
        diagnostic.detail for diagnostic in rejected.diagnostics
    )


@command_line.default
async def main(
    task: str,
    /,
    *,
    slow_provider: Annotated[Provider, Parameter(help="Planning model provider.")],
    slow_model: Annotated[str, Parameter(help="Planning model ID.")],
    fast_provider: Annotated[Provider, Parameter(help="Correcting model provider.")],
    fast_model: Annotated[
        str, Parameter(help="Correcting model ID. Choose a small, low-latency model.")
    ],
    slow_effort: Annotated[
        EffortChoice, Parameter(help="Reasoning effort for the planning model.")
    ] = "default",
    fast_effort: Annotated[
        EffortChoice, Parameter(help="Reasoning effort for the correcting model.")
    ] = "low",
    arm: Annotated[
        str | None, Parameter(help="Arm name. Defaults to the station's sole arm.")
    ] = None,
    camera: Annotated[
        tuple[str, ...],
        Parameter(
            help="Required station camera name. Repeat for multiple cameras.",
            negative=False,
        ),
    ] = (),
    optional_camera: Annotated[
        tuple[str, ...],
        Parameter(
            help="Station camera that may be unavailable. Repeat for multiple cameras.",
            negative=False,
        ),
    ] = (),
    server: Annotated[
        str | None, Parameter(help="Station URL. Overrides HEBBIAN_STATION_URL.")
    ] = None,
    media_server: Annotated[
        str | None, Parameter(help="Media URL. Overrides HEBBIAN_MEDIA_SERVER.")
    ] = None,
    max_replans: Annotated[
        int, Parameter(help="Interrupted plans the slow model may replace.")
    ] = 3,
    max_turns: Annotated[int, Parameter(help="Planning turns before giving up.")] = 8,
    allowed_drift_mm: Annotated[
        float,
        Parameter(help="Tool travel tolerated during one fast-loop reaction."),
    ] = 10.0,
    stop_latency_ms: Annotated[
        float, Parameter(help="Assumed time for a cancel to reach the controller.")
    ] = 100.0,
    braking_ms: Annotated[
        float, Parameter(help="Assumed time for the arm to brake at approach speed.")
    ] = 100.0,
    lever_arm_mm: Annotated[
        float,
        Parameter(help="Reach used to turn the tool speed into a joint speed cap."),
    ] = 400.0,
    transit_speed_degrees_per_second: Annotated[
        float | None,
        Parameter(
            help="Joint speed cap for transit and retreat. Defaults to the arm profile."
        ),
    ] = None,
    max_correction_mm: Annotated[
        float, Parameter(help="Largest Cartesian offset one correction may apply.")
    ] = 30.0,
    max_correction_degrees: Annotated[
        float, Parameter(help="Largest per-joint offset one correction may apply.")
    ] = 10.0,
    max_corrections_per_step: Annotated[
        int, Parameter(help="Corrections per step before asking for a new plan.")
    ] = 3,
    fast_timeout_seconds: Annotated[
        float | None,
        Parameter(
            help="Longest wait for one fast-model answer. Defaults to 2.5 times "
            "the slowest dry-run tick."
        ),
    ] = None,
    calibration_ticks: Annotated[
        int, Parameter(help="Dry-run ticks that measure the fast loop at startup.")
    ] = 3,
    people_nearby: Annotated[
        bool,
        Parameter(
            help="Tell the fast model that people close to the arm are expected and "
            "not a reason to stop. For small, low-force arms only.",
            negative=False,
        ),
    ] = False,
    calibrate_only: Annotated[
        bool,
        Parameter(
            help="Measure and print the latency budget, then exit. The arm stays "
            "still and no lease is taken.",
            negative=False,
        ),
    ] = False,
    log_file: Annotated[
        Path | None,
        Parameter(help="JSON-lines run log. Defaults to the temporary directory."),
    ] = None,
    debug_plan_offset_mm: Annotated[
        tuple[float, float, float] | None,
        Parameter(
            help="Fault injection: shift the first plan's pose targets by X Y Z mm.",
            negative=False,
        ),
    ] = None,
) -> int | None:
    print(
        "Example agent. A slow model plans and a fast model corrects while the arm "
        "moves. Extend the example or use it as a reference for your own app.",
        file=sys.stderr,
        flush=True,
    )
    load_environment()
    slow_model, fast_model = slow_model.strip(), fast_model.strip()
    if not slow_model or not fast_model:
        command_line.error_console.print(
            "Pass nonempty model IDs with --slow-model and --fast-model"
        )
        return 2
    for provider in dict.fromkeys((slow_provider, fast_provider)):
        if configured_api_key(provider, os.environ) is None:
            command_line.error_console.print(
                f"Set {provider.upper()}_API_KEY before running the agent"
            )
            return 2
    if calibration_ticks < 1:
        command_line.error_console.print("--calibration-ticks must be at least 1")
        return 2
    settings = Settings(
        allowed_drift_mm=allowed_drift_mm,
        stop_latency_seconds=stop_latency_ms / 1000,
        braking_seconds=braking_ms / 1000,
        lever_arm_mm=lever_arm_mm,
        transit_speed_degrees=transit_speed_degrees_per_second,
        fast_timeout_seconds=fast_timeout_seconds,
        max_correction_mm=max_correction_mm,
        max_correction_degrees=max_correction_degrees,
        max_corrections_per_step=max_corrections_per_step,
        max_replans=max_replans,
        max_turns=max_turns,
        calibration_ticks=calibration_ticks,
        debug_plan_offset_mm=debug_plan_offset_mm,
        people_expected=people_nearby,
    )
    log_path = log_file or (
        Path(tempfile.gettempdir())
        / "rua-fast-slow"
        / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.jsonl"
    )

    def announce(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    with (
        agent_tracer_provider() as tracer_provider,
        agent_span(
            tracer_provider.get_tracer("hebbian.agent"),
            "agent run",
            {
                "gen_ai.provider.name": slow_provider,
                "gen_ai.request.model": slow_model,
                "hebbian.fast.provider": fast_provider,
                "hebbian.fast.model": fast_model,
            },
        ) as span,
    ):
        span_context = span.get_span_context()
        if span_context.is_valid:
            announce(f"Trace ID: {span_context.trace_id:032x}")
        async with AsyncExitStack() as stack:
            station = await stack.enter_async_context(
                StationClient(server, media_server=media_server)
            )
            try:
                arm_name = await station.resolve_arm_name(arm)
            except ValueError as error:
                command_line.error_console.print(str(error), markup=False)
                return 2
            log = RunLog(log_path)
            stack.callback(log.close)
            announce(f"Run log: {log_path}")
            log.write(
                "run_started",
                task=task,
                arm=arm_name,
                cameras=list(camera),
                optional_cameras=list(optional_camera),
                slow=f"{slow_provider}:{slow_model}",
                fast=f"{fast_provider}:{fast_model}",
            )
            slow = await open_model(
                stack,
                slow_provider,
                slow_model,
                SlowPlan,
                effort=None if slow_effort == "default" else slow_effort,
                fast=False,
                tracer_provider=tracer_provider,
            )
            fast = await open_model(
                stack,
                fast_provider,
                fast_model,
                FastDecision,
                effort=None if fast_effort == "default" else fast_effort,
                fast=True,
                tracer_provider=tracer_provider,
            )
            agent = FastSlowAgent(
                station,
                None,
                arm_name,
                camera,
                optional_cameras=optional_camera,
                slow=slow,
                fast=fast,
                settings=settings,
                log=log,
                tracer=tracer_provider.get_tracer("hebbian.agent"),
                announce=announce,
            )
            # ROBOT-SAFETY: The fast loop is measured before the lease is taken
            # and the arm is enabled, so an unusable model never reaches motion.
            try:
                budget = await agent.calibrate()
            except (CalibrationError, ObservationUnavailable) as error:
                command_line.error_console.print(str(error), markup=False)
                return 1
            announce(describe_budget(budget, settings, agent.profile_max_joint_speed))
            announce(f"Fast model timeout: {agent.fast_timeout_seconds:.1f} s")
            if calibrate_only:
                return 0
            try:
                agent.lease = await stack.enter_async_context(
                    station.holding_lease(task, required_cameras=list(camera))
                )
            except LeaseHeldElsewhere as error:
                command_line.error_console.print(
                    f"{error}. Release it before starting.", markup=False
                )
                return 1
            station_arm = station.arm(arm_name)
            if (await station_arm.state()).mode != ArmMode.holding:
                enabled = await station_arm.enable()
                if not enabled.completed:
                    raise SystemExit(f"Could not enable the arm: {enabled}")
            result = await agent.run(task)
    print(f"{result.status}: {result.detail}")
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    command_line()
