# Object Scanner: agentic real-to-sim with an SO-101

A robot-use agent (Gemini or OpenAI + [Hebbian RUA](https://github.com/Hebbian-Robotics/rua)) that
looks at a real object with the wrist camera, **pokes it** to discover hinges, springs and
softness, and writes an **interactive MuJoCo (MJCF) model** of it. It then checks that model
against reality by rendering it from the exact camera poses it photographed from, and by
replaying each real poke on the model.

```
 capture_view ──► REAL images + camera poses ─┐
 poke ──────────► before / pressed / after ───┤
                                              ▼
                       Gemini writes MJCF (shape, texture, joints, springs, flex)
                                              │
 write_model ◄── render model from the same camera poses: REAL | MODEL side by side
 replay_poke ◄── drive a probe along the recorded poke: does the lid / door / foam
                 move like the real one did?
                                              │
                 iterate ─► finish ─► `scanner twin` drops the object into the RUA
                                      MuJoCo world, so the sim arm can use the digital twin
```

## Layout

| Path | What it does |
| --- | --- |
| `scanner/robot.py` | Arm actions through the RUA SDK: aim the **camera** (batched pose previews pick the reachable gripper pose whose camera points best at the target), poke with the closed gripper, a high joint-space ready pose between moves, recovery after protective stops |
| `scanner/geometry.py` | Frames, and the wrist-camera-in-tool-frame transform measured from the SO-101 model |
| `scanner/model.py` | Compiles and checks the MJCF, settles it under gravity, renders REAL \| MODEL composites, replays pokes with a mocap probe, exports a twin world |
| `scanner/agent.py` | The function-calling loop (Gemini or OpenAI Responses API) and its system prompt |
| `scanner/cli.py` | `scan`, `selftest`, `models`, `twin`, `view` |
| `sim/run_world.py` | Runs RUA's MuJoCo fixture with a custom world |
| `sim/worlds/spring_lid_box.xml` | Ground-truth test object: a box with a spring-loaded hinged lid |

## Setup (done once)

```sh
cd ~/projects/hackathons/rua/object-scanner
uv sync
cp .env.example .env     # then set GEMINI_API_KEY and GEMINI_MODEL
uv run scanner models    # lists model IDs your key can use
```

The RUA checkout (`~/projects/hackathons/rua`, tag v0.1.8) has its SO-101 assets prepared and the
`examples/mujoco_sim` environment synced. This project uses the prebuilt `hebbian-rua`
wheel, so no Rust toolchain is needed.

## Run in simulation

Three terminals:

```sh
# 1. station (simulated arm)
cd ~/projects/hackathons/rua/object-scanner
uv run rua serve --local-only-no-remote-cameras --no-recording \
  --profile ~/projects/hackathons/rua/examples/mujoco_sim/profiles/single.toml \
  --profile-directory ~/projects/hackathons/rua/profiles \
  --work-directory /tmp/hebbian-station --simulator-connect-seconds 300

# 2. MuJoCo with the test object and a live 3D window (drop --viewer for headless;
#    the window needs mjpython on macOS, plain python is fine without it)
uv run --project ../examples/mujoco_sim mjpython sim/run_world.py \
  --socket-directory /tmp/hebbian-station --world sim/worlds/spring_lid_box.xml --viewer

# 3. scanner
uv run scanner selftest --sim                  # no LLM: views, a lid poke, renders, replay
uv run scanner scan --sim --target-mm 250,0,30 # the Gemini agent
```

The agent runs on Gemini by default. To use OpenAI, set `OPENAI_API_KEY` and
`OPENAI_MODEL` in `.env`, then:

```sh
uv run scanner models --provider openai            # model IDs your key can use
uv run scanner scan --sim --provider openai        # or set SCANNER_PROVIDER=openai
```

The hackathon submission must use Gemini 4. Use OpenAI to compare models or as a fallback
while developing.

Optional browser viewer (RUA's own UI: 3D arm, joint telemetry, manual control). It was
built once with `npx pnpm@12.16.1 install --frozen-lockfile && npx pnpm@12.16.1 build` from
the RUA root; the global pnpm 9 cannot read the lockfile. Start it with:

```sh
cd ~/projects/hackathons/rua && npx pnpm@12.16.1 start:viewer   # http://127.0.0.1:8793/viewer/
```

Only one client can control the arm at a time. If the viewer holds it in **Manual** mode,
disable the arm there before running the scanner.

Each run writes `runs/<timestamp>-*/`: `views/*.jpg`, `captures.json` (camera poses and
pokes), `model/object_vN.xml` + `textures/`, and `transcript.md`. `selftest` also writes the
`compare_view*.jpg` and `replay_poke*.jpg` composites. With the ground-truth model these
should look nearly identical. If they do, camera registration is correct.

```sh
uv run scanner view runs/<run>/model/object.xml   # interactive MuJoCo viewer
uv run scanner twin runs/<run>/model/object.xml   # object + RUA floor -> twin_world.xml
```

## On the real arm (hackathon day)

1. Calibrate the SO-101 (`~/projects/hackathons/rua/docs/so101-calibration.md`) and start the station
   with `uv run rua serve` and the wrist camera (`docs/cameras.md`). Add a phone as an
   overhead camera with `uv run hebbian-rua phone-invite overhead`: the agent sees it through
   `capture_scene_cameras`.
2. Put the object about 25 cm in front of the base, on the centre line. `--target-mm` is its
   rough centre. Reach is tight: the SO-101 sees the object only from its own side, at
   camera elevations of about 35–80°.
3. Measure the real wrist camera's vertical field of view and pass `--fovy` (or set
   `SCANNER_WRIST_FOVY`). If REAL and MODEL panels are offset, refine
   `TOOL_TO_CAMERA_*` in `geometry.py`.
4. Run `uv run scanner selftest` first, without `--sim`. After any protective stop it
   asks you to check the arm and press Enter before approving recovery.
5. Run `uv run scanner scan`, supervise, and keep the power cutoff in reach.

## Known limits and ideas

- **Side and back views.** A 5-DOF arm always looks outward from its base. A cheap
  turntable under the object, rotated between survey passes, is the easiest fix. It would
  need a per-pass object rotation in `captures.json`.
- The station does not know about the object, so collision avoidance is just the high
  ready pose between moves plus gentle pokes. Protective stops catch the rest.
- Push depth is capped at 30 mm. Pokes return the shortfall and joint efforts as cues for
  stiffness.
- Older images are pruned from the Gemini context (the last 5 image messages are kept).
