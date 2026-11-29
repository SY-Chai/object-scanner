"""The agent loop (Gemini or OpenAI): look, poke, write MJCF, compare against reality, repeat."""

import base64
import json
import shutil
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types
from PIL import Image

from scanner import model as mjcf
from scanner.robot import MotionRefused, ScannerRobot

SYSTEM_PROMPT = """\
You are a real-to-sim modelling agent controlling an SO-101 robot arm with a wrist camera.
Your job: build an accurate, interactive MuJoCo (MJCF) model of the object on the table,
including its shape, size, colours/texture, articulation (hinges, slides) and compliance.

FRAME (millimetres in tool arguments): +X forward from the arm base, +Y left, +Z up,
tabletop at Z = 0. The object sits roughly at {target_mm}. capture_view aims the wrist CAMERA
at a point; the arm is a small 5-DOF arm, so it views best looking outward from its base
at camera elevations 35..80 and ~170 mm range. It always looks outward from its base, so
heading offsets barely change the view. The result reports
the achieved elevation and aim error. It cannot see the far side of the object; reason
about it from what you can see and touch. Refused viewpoints are normal: try another.

WORKFLOW
1. Survey: capture_view from several elevations (e.g. 85, 60, 35) and small heading offsets
   (-20..20). Also call capture_scene_cameras for fixed cameras. Estimate dimensions in mm
   from multiple views; the camera poses are given so you can triangulate.
2. Hypothesise parts and joints. Test each hypothesis physically with poke: push lids,
   doors, buttons, flaps; press soft regions. Compare before/pressed/after images:
   - part rotated then returned -> spring-loaded hinge; stayed -> free hinge with friction.
   - shortfall_mm large with outcome stopped_short -> rigid contact; small shortfall and
     visible dent -> compliant/soft.
   Keep pokes gentle (depth 5-20 mm). Never poke the table directly.
3. Model: write_model with a complete MJCF file. Then study the REAL | MODEL composites
   and fix size, position, colour and joint errors. Use crop_texture to texture faces with
   real image patches. Use replay_poke to check that joints, ranges, stiffness and damping
   reproduce what the real object did. Iterate until renders and replays match closely.
4. finish with a short report of the parts, joints and remaining uncertainty.

MJCF RULES
- A complete <mujoco> file. Use <compiler angle="degree"/>. Metres inside MJCF.
- Exactly one top-level body named "object", placed in WORLD coordinates (pos on the table).
  Do not add a floor or lights; the scanner adds them. Do not add a freejoint unless the
  object really slides on the table.
- Child bodies + <joint type="hinge|slide" axis=".." range=".." damping=".." stiffness=".."
  springref=".."/> for articulation. Give geoms realistic mass or density.
- Deformable parts: <flexcomp> (e.g. type="grid" dim="2" for cloth, type="box"/"ellipsoid" with
  dim="3" for soft solids) with <elasticity young=".." poisson=".." damping=".."/>.
- Textures from crop_texture: <texture name="t" type="2d" file="textures/NAME.png"/>
  <material name="m" texture="t"/>.

Be efficient: every robot motion takes real time. Explain your reasoning briefly before
each tool call.
"""


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


VECTOR = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

TOOL_SPECS = [
    (
        "capture_view",
        "Move the wrist camera to look at a point and take a photo. Returns the image and "
        "the camera pose. Refused if the arm cannot reach the viewpoint.",
        _schema(
            {
                "target_mm": VECTOR | {"description": "World point to look at, mm."},
                "elevation_deg": {
                    "type": "number",
                    "description": "Camera look-down angle, 20..85; 90 = top-down.",
                },
                "heading_offset_deg": {"type": "number", "description": "-30..30, default 0."},
                "distance_mm": {
                    "type": "number",
                    "description": "Camera to target distance, 140..220, default 170.",
                },
                "label": {"type": "string"},
            },
            ["target_mm", "elevation_deg", "label"],
        ),
    ),
    (
        "capture_scene_cameras",
        "Photos from every fixed (non-wrist) camera, e.g. an overhead phone. No arm motion.",
        _schema({}, []),
    ),
    (
        "poke",
        "Push the closed gripper tip into the object at a contact point along a direction, "
        "then retreat. Returns before/pressed/after images, whether the arm stopped short "
        "(resistance) and the shortfall in mm.",
        _schema(
            {
                "contact_mm": VECTOR | {"description": "Surface point to touch, mm."},
                "direction": VECTOR | {"description": "Push direction (world), e.g. [0,0,-1]."},
                "depth_mm": {"type": "number", "description": "Push past contact, 3..30."},
                "label": {"type": "string"},
            },
            ["contact_mm", "direction", "depth_mm", "label"],
        ),
    ),
    (
        "crop_texture",
        "Save a rectangle of a captured view as a PNG texture for the MJCF model.",
        _schema(
            {
                "view_id": {"type": "integer"},
                "box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "[left, top, right, bottom] as fractions 0..1 of the image.",
                },
                "name": {"type": "string", "description": "Letters, digits, underscores."},
            },
            ["view_id", "box", "name"],
        ),
    ),
    (
        "write_model",
        "Save and compile an MJCF model of the object, settle it under gravity and render "
        "it from captured viewpoints beside the real images.",
        _schema(
            {
                "mjcf": {"type": "string", "description": "Complete <mujoco> XML."},
                "compare_view_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Views to render (default: up to 4 survey views).",
                },
            },
            ["mjcf"],
        ),
    ),
    (
        "replay_poke",
        "Replay a recorded real poke on the current model with a probe and show REAL | MODEL "
        "for each phase plus model joint positions.",
        _schema({"poke_id": {"type": "integer"}}, ["poke_id"]),
    ),
    (
        "finish",
        "End the scan with a report.",
        _schema({"report": {"type": "string"}}, ["report"]),
    ),
]

KEEP_IMAGE_MESSAGES = 5
PROVIDERS = ("gemini", "openai")
NUDGE = "Continue with a tool call, or call finish."


class ScannerAgent:
    def __init__(
        self,
        robot: ScannerRobot,
        model_name: str,
        target_mm: list[float],
        fovy: float,
        run_directory: Path,
        provider: str = "gemini",
    ) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}")
        self.robot = robot
        self.model_name = model_name
        self.provider = provider
        self.target_mm = target_mm
        self.fovy = fovy
        self.run_directory = run_directory
        self.model_directory = run_directory / "model"
        (self.model_directory / "textures").mkdir(parents=True, exist_ok=True)
        self.model_path: Path | None = None
        self.model_versions = 0
        self.report: str | None = None
        self.log = (run_directory / "transcript.md").open("a")

    # ----- tools -------------------------------------------------------------------
    async def capture_view(self, target_mm, elevation_deg, label, heading_offset_deg=0.0, distance_mm=170.0):
        view = await self.robot.look_at(
            np.asarray(target_mm, dtype=float) / 1000,
            float(elevation_deg),
            float(heading_offset_deg),
            float(distance_mm) / 1000,
            label,
        )
        return view.summary() | {"aim": view.request}, [(f"view {view.id}: {label}", Path(view.image).read_bytes())]

    async def capture_scene_cameras(self):
        names = [
            name
            for name in await self.robot.station.camera_names()
            if name != self.robot.wrist_camera
        ]
        images = []
        for name in names:
            frame = await self.robot.station.camera_jpeg(name)
            images.append((f"fixed camera {name}", frame.jpeg))
        return {"cameras": names}, images

    async def poke(self, contact_mm, direction, depth_mm, label):
        depth = min(max(float(depth_mm), 3.0), 30.0) / 1000
        poke = await self.robot.poke(
            np.asarray(contact_mm, dtype=float) / 1000,
            np.asarray(direction, dtype=float),
            depth,
            label,
        )
        by_id = {view.id: view for view in self.robot.views}
        images = [
            (f"poke {poke.id} {phase} (view {view_id})", Path(by_id[view_id].image).read_bytes())
            for phase, view_id in poke.views.items()
        ]
        return poke.summary(), images

    async def crop_texture(self, view_id, box, name):
        view = self.robot.views[int(view_id)]
        safe = "".join(c for c in name if c.isalnum() or c == "_") or "texture"
        image = Image.open(view.image)
        left, top, right, bottom = (float(value) for value in box)
        width, height = image.size
        crop = image.crop(
            (int(left * width), int(top * height), int(right * width), int(bottom * height))
        )
        path = self.model_directory / "textures" / f"{safe}.png"
        crop.save(path)
        return {"file": f"textures/{safe}.png", "pixels": list(crop.size)}, [
            (f"texture {safe}", path.read_bytes())
        ]

    async def write_model(self, mjcf_text, compare_view_ids=None):
        self.model_versions += 1
        version_path = self.model_directory / f"object_v{self.model_versions}.xml"
        version_path.write_text(mjcf_text)
        survey = [view.id for view in self.robot.views if ":" not in view.label]
        view_ids = [int(v) for v in compare_view_ids] if compare_view_ids else survey[-4:]
        try:
            report, composites = mjcf.compare_views(
                version_path, self.robot.views, view_ids, self.fovy
            )
        except mjcf.ModelError as error:
            return {"version": self.model_versions, "error": str(error)}, []
        latest = self.model_directory / "object.xml"
        shutil.copyfile(version_path, latest)
        self.model_path = latest
        return {"version": self.model_versions, **report.summary()}, [
            (f"REAL | MODEL view {view_id}", image) for view_id, image in composites.items()
        ]

    async def replay_poke(self, poke_id):
        if self.model_path is None:
            return {"error": "write_model first"}, []
        poke = self.robot.pokes[int(poke_id)]
        result, images = mjcf.replay_poke(self.model_path, self.robot.views, poke, self.fovy)
        return result | {"real": poke.summary()}, [
            (f"poke {poke.id} {phase}: REAL | MODEL", image) for phase, image in images.items()
        ]

    async def finish(self, report):
        self.report = report
        return {"finished": True, "model": str(self.model_path)}, []

    # ----- loop --------------------------------------------------------------------
    def _declarations(self) -> list[types.Tool]:
        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=name, description=description, parameters_json_schema=schema
                    )
                    for name, description, schema in TOOL_SPECS
                ]
            )
        ]

    async def _dispatch(self, name: str, arguments: dict):
        if name == "write_model":
            arguments = {"mjcf_text": arguments.get("mjcf", ""), **{k: v for k, v in arguments.items() if k != "mjcf"}}
        handler = getattr(self, name, None) if name in {spec[0] for spec in TOOL_SPECS} else None
        if handler is None:
            return {"error": f"unknown tool {name}"}, []
        try:
            return await handler(**arguments)
        except MotionRefused as refusal:
            return {"error": f"motion refused: {refusal}"}, []
        except (TypeError, ValueError, IndexError, KeyError) as error:
            return {"error": f"{type(error).__name__}: {error}"}, []

    def _prune_images(self, history: list[types.Content]) -> None:
        image_messages = [
            content
            for content in history
            if content.role == "user"
            and any(part.inline_data for part in content.parts or [])
        ]
        for content in image_messages[:-KEEP_IMAGE_MESSAGES]:
            content.parts = [
                part if not part.inline_data else types.Part.from_text(text="[older image omitted]")
                for part in content.parts
            ]

    def _write_log(self, text: str) -> None:
        print(text, flush=True)
        self.log.write(text + "\n")
        self.log.flush()

    async def _execute_calls(
        self, turn: int, calls: list[tuple[str | None, str, dict]]
    ) -> list[tuple[str | None, str, dict, list[tuple[str, bytes]]]]:
        """Run each (call_id, name, arguments) and log it; provider-neutral."""
        executed = []
        for call_id, name, arguments in calls:
            shown = {k: (v if k != "mjcf" else f"<{len(v)} chars>") for k, v in arguments.items()}
            self._write_log(f"[turn {turn}] -> {name} {json.dumps(shown)}")
            result, images = await self._dispatch(name, arguments)
            self._write_log(f"[turn {turn}] <- {json.dumps(result)[:600]}")
            executed.append((call_id, name, result, images))
        return executed

    async def run(self, task: str, max_turns: int) -> str | None:
        loop = self._run_gemini if self.provider == "gemini" else self._run_openai
        report = await loop(task, max_turns)
        if self.report is not None:
            self._write_log(f"\nREPORT\n{self.report}")
        elif report is None:
            self._write_log("Stopped without a report.")
        return self.report

    async def _run_gemini(self, task: str, max_turns: int) -> str | None:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT.format(target_mm=self.target_mm),
            tools=self._declarations(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        history: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=task)])
        ]
        nudged = False
        async with genai.Client().aio as client:
            for turn in range(1, max_turns + 1):
                self._prune_images(history)
                response = await client.models.generate_content(
                    model=self.model_name, contents=history, config=config
                )
                if not response.candidates or response.candidates[0].content is None:
                    self._write_log(f"[turn {turn}] empty response: {response.prompt_feedback}")
                    return None
                content = response.candidates[0].content
                # CONSTRAINT: keep the model's content intact; thought signatures ride on parts.
                history.append(content)
                for part in content.parts or []:
                    if part.text and not part.thought:
                        self._write_log(f"\n[turn {turn}] gemini: {part.text.strip()}")
                calls = [
                    (part.function_call.id, part.function_call.name, dict(part.function_call.args or {}))
                    for part in content.parts or []
                    if part.function_call
                ]
                if not calls:
                    if nudged:
                        return self.report
                    nudged = True
                    history.append(types.Content(role="user", parts=[types.Part.from_text(text=NUDGE)]))
                    continue
                responses, image_parts = [], []
                for call_id, name, result, images in await self._execute_calls(turn, calls):
                    key = "error" if "error" in result else "result"
                    responses.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call_id, name=name, response={key: result}
                            )
                        )
                    )
                    for caption, data in images:
                        image_parts.append(types.Part.from_text(text=caption))
                        image_parts.append(types.Part.from_bytes(data=data, mime_type=_mime(data)))
                history.append(types.Content(role="user", parts=responses))
                if image_parts:
                    history.append(types.Content(role="user", parts=image_parts))
                if self.report is not None:
                    return self.report
        self._write_log("Reached the turn limit.")
        return self.report

    async def _run_openai(self, task: str, max_turns: int) -> str | None:
        from openai import AsyncOpenAI

        tools = [
            {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": schema,
                "strict": False,
            }
            for name, description, schema in TOOL_SPECS
        ]
        pending: list[dict] = [
            {"role": "user", "content": [{"type": "input_text", "text": task}]}
        ]
        previous_id: str | None = None
        nudged = False
        async with AsyncOpenAI() as client:
            for turn in range(1, max_turns + 1):
                # WHY: stored responses keep history (and earlier images) server-side;
                # truncation="auto" drops the oldest turns if the context fills up.
                response = await client.responses.create(
                    model=self.model_name,
                    instructions=SYSTEM_PROMPT.format(target_mm=self.target_mm),
                    tools=tools,
                    input=pending,
                    store=True,
                    truncation="auto",
                    **({"previous_response_id": previous_id} if previous_id else {}),
                )
                previous_id = response.id
                if response.status != "completed":
                    self._write_log(
                        f"[turn {turn}] response {response.status}: {response.incomplete_details or response.error}"
                    )
                    return None
                if response.output_text:
                    self._write_log(f"\n[turn {turn}] openai: {response.output_text.strip()}")
                calls = []
                for item in response.output:
                    if item.type != "function_call":
                        continue
                    try:
                        arguments = json.loads(item.arguments or "{}")
                    except json.JSONDecodeError as error:
                        arguments = {"__invalid_json__": str(error)}
                    calls.append((item.call_id, item.name, arguments))
                if not calls:
                    if nudged:
                        return self.report
                    nudged = True
                    pending = [{"role": "user", "content": [{"type": "input_text", "text": NUDGE}]}]
                    continue
                pending = []
                image_messages = []
                for call_id, name, result, images in await self._execute_calls(turn, calls):
                    key = "error" if "error" in result else "result"
                    pending.append(
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": json.dumps({key: result}),
                        }
                    )
                    if images:
                        content = [{"type": "input_text", "text": f"Images from tool call {call_id} ({name})."}]
                        for caption, data in images:
                            content.append({"type": "input_text", "text": caption})
                            content.append(
                                {
                                    "type": "input_image",
                                    "image_url": f"data:{_mime(data)};base64,"
                                    + base64.standard_b64encode(data).decode("ascii"),
                                    "detail": "auto",
                                }
                            )
                        image_messages.append({"role": "user", "content": content})
                # CONSTRAINT: every function_call_output must come before other input items.
                pending.extend(image_messages)
                if self.report is not None:
                    return self.report
        self._write_log("Reached the turn limit.")
        return self.report


def _mime(data: bytes) -> str:
    return "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
