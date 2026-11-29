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
      Gemini writes a Blender script (part meshes) + MJCF (joints, springs, mass, flex)
                                              │
 write_model ◄── render model from the same camera poses: REAL | MODEL side by side
 replay_poke ◄── drive a probe along the recorded poke: does the lid / door / foam
                 move like the real one did?
                                              │
                 iterate ─► finish ─► `scanner twin` drops the object into the RUA
                                      MuJoCo world, so the sim arm can use the digital twin
```

## Results on the real arm

Scanned on a physical SO-101 with the wrist camera and a fixed phone camera in front of the
arm. The agent pressed, lifted and turned each object itself, then baked the photos onto the
parts it modelled in Blender.

| Real plush | Scanned model |
| --- | --- |
| <img src="docs/images/plush-photo.jpg" alt="Yellow plush toy lying on its back on the scanning mat" width="320"> | <img src="docs/images/plush-model.jpg" alt="MuJoCo model of the plush with its photo texture" width="320"> |

The plush model squishes on a spring-loaded slide and springs back, as the real one did
under a 16 mm press; its head, limbs, tail and tag swing on jointed links. Its texture still
shows seams where the modelled limbs do not quite match the real shape.

| Real keyswitch | Scanned model |
| --- | --- |
| <img src="docs/images/keyswitch-photo.jpg" alt="Mechanical keyswitch keychain with an F10 keycap on the scanning mat" width="320"> | <img src="docs/images/keyswitch-model.jpg" alt="MuJoCo model of the keyswitch keychain with its keycap and chain" width="320"> |

The keyswitch keychain: the keycap is a spring-loaded slide with 4 mm of travel that
returns when released, and the chain is a string of jointed links.

## Layout

| Path | What it does |
| --- | --- |
| `scanner/robot.py` | Arm actions through the RUA SDK: aim the **camera** (batched pose previews pick the reachable gripper pose whose camera points best at the target), poke with the closed gripper, a high joint-space ready pose between moves, recovery after protective stops |
| `scanner/geometry.py` | Frames, and the wrist-camera-in-tool-frame transform measured from the SO-101 model |
| `scanner/parts.py` | Runs the agent's Blender script headless, gives each part convex collision pieces (CoACD when it is concave), and wires the part meshes into the MJCF |
| `scanner/blender_harness.py` | Runs inside Blender: executes the script, saves the editable scene, unwraps each part's UVs and exports one OBJ per part in world metres with its size, volume and watertightness |
| `scanner/texture.py` | Projects the photos onto each part through the known camera poses: depth-tested visibility, a small per-photo shift to absorb pose error, the most head-on view per texel |
| `scanner/occluders.py` | Poses the SO-101 model (from the RUA checkout's cache) as it was for each photo, so the jaws and links hide what is behind them instead of being painted onto the object |
| `scanner/model.py` | Assembles and checks the MJCF, settles it under gravity, renders REAL \| MODEL composites, replays pokes with a mocap probe, exports a twin world |
| `scanner/agent.py` | The function-calling loop (Gemini or OpenAI Responses API) and its system prompt |
| `scanner/cli.py` | `scan`, `selftest`, `models`, `twin`, `view` |
| `sim/run_world.py` | Runs RUA's MuJoCo fixture with a custom world |
| `sim/worlds/spring_lid_box.xml` | Ground-truth test object: a box with a spring-loaded hinged lid |
| `sim/worlds/vintage_lighter.xml` | Ground-truth test object from a real scan (Poly Haven, CC0): a textured flip-top lighter, 39 x 14 x 53 mm, with a hinged lid (open, 65 mm tall) and a flint wheel. Fixed to the table, so scan it with `--fixed-object --target-mm 250,0,35` |

## Setup (done once)

```sh
cd ~/projects/hackathons/rua/object-scanner
uv sync
cp .env.example .env     # then set GEMINI_API_KEY and GEMINI_MODEL
uv run scanner models    # lists model IDs your key can use
```

The agent models geometry in [Blender](https://www.blender.org/download/) (tested with 5.3),
run headless. The scanner looks for `/Applications/Blender.app` and then `blender` on
`PATH`; set `SCANNER_BLENDER` to use another executable. The Blender script is written by
the model and runs as ordinary Python with your user's permissions, so scan only with a
model provider you trust, and review `runs/<run>/model/parts/build*/script.py` if in doubt.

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
pokes), `model/` and `transcript.md`. In `model/`, `object_vN_source.xml` is the agent's
MJCF, `object_vN.xml` the assembled model, `object.xml` the latest one, and
`textures/vN/NAME.png` the photo texture of each part. `parts/buildK/` holds each Blender
build: `script.py`, `scene.blend` (the agent's scene with live modifiers, in millimetres;
open it in Blender), the part meshes `NAME.obj` (world metres, with UVs) and
`report.json`. `selftest` also writes the
`compare_view*.jpg` and `replay_poke*.jpg` composites. With the ground-truth model these
should look nearly identical. If they do, camera registration is correct.

```sh
uv run scanner view runs/<run>/model/object.xml   # interactive MuJoCo viewer
uv run scanner twin runs/<run>/model/object.xml   # object + RUA floor -> twin_world.xml
```

## On the real arm (hackathon day)

1. Set up the station as in the organisers' setup skill
   (https://github.com/Hebbian-Robotics/rua-hackathon-skill), from `~/projects/hackathons/rua`:

   ```sh
   lk cloud auth                     # once; LiveKit is needed for video, recording and phones
   arm_config_directory="$(pwd)/../so101-arm-configs"
   git clone https://github.com/Hebbian-Robotics/so101-arm-configs.git "$arm_config_directory"
   uvx --from hebbian-rua==0.1.8 rua so101-discover --so101-config-directory "$arm_config_directory"
   uvx --from hebbian-rua==0.1.8 rua serve --so101-config-directory "$arm_config_directory"
   uvx --from hebbian-rua==0.1.8 rua status --camera wrist   # second terminal: wait for "video published"
   ```

   Calibrate (`docs/so101-calibration.md`) only if discovery finds no registry entry for
   your arm. Press **Record now** in the viewer before a scan to record it.
2. Add the front camera (the Raspberry Pi camera facing the arm). Create an invite with
   `uvx --from hebbian-rua==0.1.8 hebbian-rua phone-invite front`, open the printed link
   in Chromium on the Pi, allow the camera and tap **Start streaming**. It appears as
   `phone_front`. Don't move it after the next step.
3. Calibrate the front camera with the object **removed**. The gripper visits about 15
   points up to 32 cm out and 20 cm up:

   ```sh
   uv run scanner calibrate --camera phone_front
   ```

   Check `calibration/phone_front/overlay.png`: red (detected fingertips) and green
   (fitted) should sit on top of each other. Rerun it if the camera moves. Calibrated
   cameras become views with known poses in `capture_scene_cameras`, so the agent's
   model is compared against them too, and they enable `pick_and_show`.
4. Put the object about 25 cm in front of the base, on the centre line. `--target-mm` is its
   rough centre (default 250,0,30). Reach is tight: `capture_view` sees the object from the
   arm's side at camera elevations of about 35–80°. `orbit_view` reaches its far side if it
   is under about 60 mm tall. `pick_and_show` grips taller objects from above (top 32 mm,
   fingertips at most ~73 mm up), turns them up to ~250° in front of the calibrated front
   camera and puts them back. It needs the object under ~65 mm wide across the jaws and
   light (under ~200 g).
   The scan assumes the object is loose on the table. The agent presses down rather than
   sideways, checks each poke's `scene_change_percent` for sliding, and models the object
   with a `<freejoint/>`. If you tape the object down, pass `--fixed-object`.
   `sim/worlds/button_tin.xml` and `sim/worlds/color_block.xml` (a 90 mm block with a
   different colour on each side, for `pick_and_show`) are loose test objects. Both have a
   front camera that `run_world.py` serves as `sim_overview`.
5. Measure the real wrist camera's vertical field of view and pass `--fovy` (or set
   `SCANNER_WRIST_FOVY`). If REAL and MODEL panels are offset, refine
   `TOOL_TO_CAMERA_*` in `geometry.py`.
6. Run `uv run scanner selftest` first, without `--sim`. After any protective stop it
   asks you to check the arm and press Enter before approving recovery. The selftest
   pokes straight down at (255, 0, 72) mm, the sim lid. Keep that spot clear or put
   something soft there. Its MODEL panels show the sim box, so use them only to check
   that the camera lines up.
7. Run `uv run scanner scan`, supervise, and keep the power cutoff in reach.

## Known limits and ideas

- **Geometry.** Parts are modelled from photos and measurements, so accuracy depends on how
  well the views constrain each dimension. Use the part sizes `write_model` reports to check
  them. A concave part takes ~30 s the first time for CoACD; unchanged parts are cached.
  Collision uses the convex pieces, while looks and mass use the exact mesh.
- **Textures.** Colours come only from the photos, so surfaces no photo saw (the underside,
  the unreachable -Y side) take the part's average colour; `write_model` reports each
  part's `surface_seen_percent`. The photos' lighting is baked in. Texture accuracy depends
  on the model's shape matching the object and on each photo being taken where the joints
  say: capture waits for a still frame, and the baker shifts each photo by up to 20 px to
  absorb small pose error, but not larger mismatches. Without the RUA SO-101 model cache
  (`.cache/so101-mujoco-model`, made when the simulator first runs), the arm is not
  masked out.

- **Side and back views.** `capture_view` always looks outward from the base. `orbit_view`
  points the gripper straight down over the object with the jaws open and rolls the wrist,
  so the off-axis camera circles it at ~65° elevation. It reaches azimuths of about
  -180..-115 and -75..180, which includes the far side (0). The fingertips can point
  straight down only up to ~73 mm (60 mm at 280 mm out), so this works for objects up to
  about 60 mm tall. The fixed jaw still covers the lower left of those frames. Taller
  objects use `pick_and_show` with the calibrated front camera instead.
- **Pick and show.** The station's tool point is where the jaws meet when closed, the fixed
  jaw's inner face, so the grasp goes beside the object on the fixed-jaw side, not over its
  centre. The object is lifted only ~4 mm: held near its top it leans and slips in the soft
  jaws, and lifted higher it jammed into the table and tipped over on the way back down
  (in sim). It usually goes back within 1-2 cm; `put_back_scene_change_percent` reports
  it. Each held view stores the camera's pose relative to the object in its original
  place (object motion = tool pose now x tool pose at grasp⁻¹), so renders compare directly.
- **Simulated gripper.** RUA's fixture keeps the real 10 % gripper force cap with the
  model's full jaw damping, so the jaw moves so slowly that the station's stall check stops
  it ("holding an object or blocked") and it never opens. `run_world.py` cuts the jaw
  damping to 10 %, so the gripper works in the sim at the real force.
- The station does not know about the object, so collision avoidance is just the high
  ready pose between moves plus gentle pokes. Protective stops catch the rest.
- Push depth is capped at 30 mm. Pokes return the shortfall and joint efforts as cues for
  stiffness.
- Older images are pruned from the Gemini context (the last 5 image messages are kept).
