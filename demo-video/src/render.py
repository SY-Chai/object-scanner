"""Object Scanner demo video: a small 3D motion-graphics renderer in pycairo.

Every beat is keyed to the absolute time of a spoken word (audio/timeline.json), so the
picture changes on the word that names it. Usage:
    python3 src/render.py frames            # render all frames with a process pool
    python3 src/render.py sheet 2.0 9.0 ... # write a contact sheet of the given times
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import cairo
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 1920, 1080, 30
TIMELINE = json.loads((ROOT / "audio" / "timeline.json").read_text())
LINE = {line["id"]: line for line in TIMELINE["lines"]}
DURATION = TIMELINE["duration"]

INK = (0.93, 0.94, 0.96)
ACCENT = (1.0, 0.48, 0.24)      # the focal dot, the slow model, anything "real"
CYAN = (0.36, 0.88, 0.90)       # the model, the simulation, the fast model
RED = (1.0, 0.30, 0.33)
SANS, MONO = "Ubuntu Sans", "Ubuntu Sans Mono"
PHOTOS = [
    "/tmp/claude-1000/-home-km--claude-spares-spare-5xbG2X/03dcb12f-eab3-48e8-af92-9d44b70a5c2e/scratchpad/go_wrist.jpg",
    "/tmp/claude-1000/-home-km--claude-spares-spare-5xbG2X/03dcb12f-eab3-48e8-af92-9d44b70a5c2e/scratchpad/demo_wrist.jpg",
    "/tmp/claude-1000/-home-km--claude-spares-spare-5xbG2X/03dcb12f-eab3-48e8-af92-9d44b70a5c2e/scratchpad/end_wrist.jpg",
    "/tmp/claude-1000/-home-km--claude-spares-spare-5xbG2X/03dcb12f-eab3-48e8-af92-9d44b70a5c2e/scratchpad/pick_wrist.jpg",
]


def at(line: str, index: int | None = None) -> float:
    return LINE[line]["start"] if index is None else LINE[line]["words"][index]["start"]


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ramp(t: float, start: float, seconds: float) -> float:
    return smooth((t - start) / seconds)


def window(t: float, start: float, end: float, fade: float = 0.3) -> float:
    return ramp(t, start, fade) * (1 - ramp(t, end - fade, fade))


def keys(t: float, frames: list[tuple[float, float]]) -> float:
    if t <= frames[0][0]:
        return frames[0][1]
    for (t0, v0), (t1, v1) in zip(frames, frames[1:]):
        if t <= t1:
            return v0 + (v1 - v0) * smooth((t - t0) / (t1 - t0))
    return frames[-1][1]


def spring(t: float, start: float, frequency: float = 4.5, damping: float = 6.0) -> float:
    """0 before start, settles to 1 with one overshoot."""
    x = t - start
    return 0.0 if x <= 0 else 1 - math.exp(-damping * x) * math.cos(2 * math.pi * frequency * x * 0.5)


def mix(a, b, k):
    return tuple(x + (y - x) * k for x, y in zip(a, b))


# ---------------------------------------------------------------- camera
class Camera:
    def __init__(self, azimuth: float, elevation: float, distance: float, target, focal: float = 1500.0):
        az, el = math.radians(azimuth), math.radians(elevation)
        self.target = np.asarray(target, float)
        self.position = self.target + distance * np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
        )
        forward = self.target - self.position
        self.forward = forward / np.linalg.norm(forward)
        right = np.cross(self.forward, [0, 0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)
        self.focal = focal
        self.center = (W / 2, H * 0.50)

    def project(self, point):
        relative = np.asarray(point, float) - self.position
        depth = max(float(relative @ self.forward), 1e-3)
        x = self.center[0] + self.focal * float(relative @ self.right) / depth
        y = self.center[1] - self.focal * float(relative @ self.up) / depth
        return x, y, depth


def camera_at(t: float) -> Camera:
    azimuth = keys(t, [(0, 205), (at("meet"), 222), (at("place"), 228), (at("look"), 232), (at("poke"), 246),
                       (at("turn"), 238), (at("build"), 232), (at("verify"), 300), (at("slow"), 262),
                       (at("stop"), 250), (at("twin"), 236), (at("close"), 215), (DURATION, 200)])
    elevation = keys(t, [(0, 24), (at("meet"), 30), (at("place"), 27), (at("poke"), 24), (at("build"), 26),
                         (at("verify"), 22), (at("slow"), 25), (at("twin"), 24), (DURATION, 30)])
    distance = keys(t, [(0, 0.86), (at("hook2"), 0.74), (at("meet"), 1.3), (at("place"), 0.86), (at("look"), 0.84),
                        (at("poke"), 0.72), (at("turn"), 0.78), (at("build"), 0.62), (at("verify"), 0.60),
                        (at("slow"), 0.98), (at("stop"), 0.9), (at("twin"), 0.74), (at("close"), 0.9),
                        (at("close") + 1.2, 2.6), (DURATION, 3.2)])
    target_x = keys(t, [(0, -0.12), (at("poke"), -0.03), (at("build"), 0.0), (at("slow"), -0.1), (at("twin"), -0.04)])
    return Camera(azimuth, elevation, distance, (target_x, 0.0, 0.055))


# ---------------------------------------------------------------- drawing helpers
def text(ctx, value: str, x: float, y: float, size: float, color=INK, alpha: float = 1.0, weight="normal",
         font: str = SANS, anchor: str = "left", spacing: float = 0.0) -> float:
    if alpha <= 0.003:
        return 0.0
    ctx.select_font_face(font, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if weight == "bold" else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    width = ctx.text_extents(value).x_advance + spacing * max(len(value) - 1, 0)
    if anchor == "center":
        x -= width / 2
    elif anchor == "right":
        x -= width
    ctx.set_source_rgba(*color, alpha)
    if spacing:
        for character in value:
            ctx.move_to(x, y)
            ctx.show_text(character)
            x += ctx.text_extents(character).x_advance + spacing
    else:
        ctx.move_to(x, y)
        ctx.show_text(value)
    ctx.new_path()  # show_text leaves a current point that the next arc would connect to
    return width


def rounded(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def stroke3(ctx, cam: Camera, a, b, width: float, color, alpha: float = 1.0, world_width: bool = True):
    ax, ay, ad = cam.project(a)
    bx, by, bd = cam.project(b)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(cam.focal * width / ((ad + bd) / 2) if world_width else width)
    ctx.set_source_rgba(*color, alpha)
    ctx.move_to(ax, ay)
    ctx.line_to(bx, by)
    ctx.stroke()


def dot3(ctx, cam: Camera, point, radius_px: float, color, alpha: float = 1.0):
    x, y, _ = cam.project(point)
    ctx.set_source_rgba(*color, alpha)
    ctx.arc(x, y, radius_px, 0, 2 * math.pi)
    ctx.fill()


_photo_cache: dict[str, cairo.ImageSurface] = {}


def photo(path: str) -> cairo.ImageSurface:
    if path not in _photo_cache:
        image = Image.open(path).convert("RGB")
        side = min(image.width * 10 // 16, image.height)
        box_w = side * 16 // 10
        left, top = (image.width - box_w) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + box_w, top + side)).resize((320, 200), Image.LANCZOS).convert("RGBA")
        pixels = np.asarray(image)[:, :, [2, 1, 0, 3]].copy()
        _photo_cache[path] = cairo.ImageSurface.create_for_data(memoryview(pixels), cairo.FORMAT_ARGB32, 320, 200, 320 * 4)
        _photo_cache[path + "#keep"] = pixels  # the surface borrows this buffer
    return _photo_cache[path]


def card(ctx, index: int, x: float, y: float, scale: float, alpha: float):
    if alpha <= 0.003 or scale <= 0.01:
        return
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(scale, scale)
    rounded(ctx, -164, -104, 328, 208, 14)
    ctx.set_source_rgba(1, 1, 1, 0.95 * alpha)
    ctx.fill()
    rounded(ctx, -160, -100, 320, 200, 11)
    ctx.clip()
    ctx.set_source_surface(photo(PHOTOS[index]), -160, -100)
    ctx.paint_with_alpha(alpha)
    ctx.restore()


# ---------------------------------------------------------------- the object
BASE = (0.105, 0.078, 0.05)     # x, y, z extents
LID_THICKNESS = 0.012
REAL_COLORS = {
    "base": (0.80, 0.56, 0.32), "lid": (0.96, 0.76, 0.30), "far": (0.18, 0.77, 0.71), "inside": (0.32, 0.20, 0.12),
}
MODEL_GREY = (0.16, 0.21, 0.33)
LIGHT = np.array([-0.45, -0.35, 0.82]) / np.linalg.norm([-0.45, -0.35, 0.82])


def box_faces(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    return [
        ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
        ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
        ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0)),
        ([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], (-1, 0, 0)),
        ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
    ]


def object_faces(position, yaw: float, lid_degrees: float, explode: float):
    """World-space faces of the box and its hinged lid: (points, normal, part, role)."""
    bx, by, bz = BASE
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    lid = math.radians(lid_degrees)

    def world(point):
        x, y, z = point
        return np.array([position[0] + x * cos_y - y * sin_y, position[1] + x * sin_y + y * cos_y, position[2] + z])

    def turned(normal):
        x, y, z = normal
        return np.array([x * cos_y - y * sin_y, x * sin_y + y * cos_y, z])

    faces = []
    for points, normal in box_faces((-bx / 2, -by / 2, 0), (bx / 2, by / 2, bz)):
        role = "far" if normal == (1, 0, 0) else ("inside" if normal == (0, 0, 1) else "base")
        faces.append(([world(p) for p in points], turned(normal), "base", role))
    # The lid turns about the hinge on the far (+x) top edge and lifts when exploded.
    hinge = np.array([bx / 2, 0.0, bz])
    for points, normal in box_faces((-bx, -by / 2, 0), (0, by / 2, LID_THICKNESS)):
        def swing(point):
            x, y, z = point
            return (hinge[0] + x * math.cos(lid) + z * math.sin(lid), y,
                    hinge[2] + explode - x * math.sin(lid) + z * math.cos(lid))
        nx, ny, nz = normal
        lid_normal = (nx * math.cos(lid) + nz * math.sin(lid), ny, -nx * math.sin(lid) + nz * math.cos(lid))
        faces.append(([world(swing(p)) for p in points], turned(lid_normal), "lid", "lid"))
    return faces


def draw_object(ctx, cam: Camera, position, yaw, lid_degrees, *, solid=1.0, wire=0.0, texture=1.0, explode=0.0,
                tint=None, scale_alpha=1.0):
    faces = object_faces(position, yaw, lid_degrees, explode)
    faces.sort(key=lambda face: -np.mean([cam.project(p)[2] for p in face[0]]))
    for points, normal, _part, role in faces:
        if float(normal @ (cam.position - points[0])) <= 0:
            continue
        shade = 0.42 + 0.58 * max(0.0, float(normal @ LIGHT))
        color = mix(MODEL_GREY, REAL_COLORS[role], texture)
        if tint is not None:
            color = mix(color, tint, 0.35)
        projected = [cam.project(p)[:2] for p in points]
        ctx.move_to(*projected[0])
        for point in projected[1:]:
            ctx.line_to(*point)
        ctx.close_path()
        if solid > 0.003:
            ctx.set_source_rgba(*(channel * shade for channel in color), solid * scale_alpha)
            ctx.fill_preserve()
            ctx.set_source_rgba(0, 0, 0, 0.25 * solid * scale_alpha)
            ctx.set_line_width(1.5)
        if wire > 0.003:
            ctx.set_source_rgba(*CYAN, wire * scale_alpha)
            ctx.set_line_width(2.4)
            ctx.stroke()
            for x, y in projected:
                ctx.set_source_rgba(*CYAN, wire * scale_alpha)
                ctx.arc(x, y, 4.0, 0, 2 * math.pi)
                ctx.fill()
        else:
            ctx.stroke()


def hinge_points(position, yaw):
    bx, by, bz = BASE
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    ends = []
    for y in (-by / 2 - 0.02, by / 2 + 0.02):
        ends.append(np.array([position[0] + bx / 2 * cos_y - y * sin_y, position[1] + bx / 2 * sin_y + y * cos_y,
                              position[2] + bz]))
    return ends


# ---------------------------------------------------------------- the arm
ARM_BASE = np.array([-0.31, 0.0, 0.0])
L1 = L2 = 0.175
TOOL = 0.085


def arm_points(tip, direction):
    direction = np.asarray(direction, float)
    direction /= np.linalg.norm(direction)
    wrist = np.asarray(tip, float) - direction * TOOL
    shoulder = ARM_BASE + [0, 0, 0.07]
    delta = wrist - shoulder
    yaw = math.atan2(delta[1], delta[0])
    radial = math.hypot(delta[0], delta[1])
    reach = min(math.hypot(radial, delta[2]), L1 + L2 - 1e-3)
    lift = math.atan2(delta[2], radial) + math.acos(max(-1, min(1, (L1**2 + reach**2 - L2**2) / (2 * L1 * reach))))
    out = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    elbow = shoulder + L1 * (math.cos(lift) * out + math.sin(lift) * np.array([0, 0, 1.0]))
    side = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    return shoulder, elbow, wrist, np.asarray(tip, float), side, direction


def draw_arm(ctx, cam: Camera, tip, direction, grip: float, *, wire: float, alpha: float = 1.0, halo: float = 0.0):
    shoulder, elbow, wrist, tip, side, direction = arm_points(tip, direction)
    body, joint = (0.90, 0.90, 0.88), (0.12, 0.13, 0.16)
    segments = [(ARM_BASE, shoulder, 0.05), (shoulder, elbow, 0.036), (elbow, wrist, 0.032)]
    opening = 0.012 + 0.03 * grip
    fingers = [(wrist + side * 0.014 * sign, tip + side * opening * sign, 0.014) for sign in (-1, 1)]
    if halo > 0.003:
        x, y, _ = cam.project(wrist)
        for radius, strength in ((70, 0.22), (110, 0.1)):
            ctx.set_source_rgba(*RED, strength * halo * alpha)
            ctx.arc(x, y, radius, 0, 2 * math.pi)
            ctx.fill()
    solid = (1 - wire) * alpha
    if solid > 0.003:
        stroke3(ctx, cam, ARM_BASE + [0, 0, 0.004], ARM_BASE + [0, 0, 0.012], 0.11, joint, solid)
        for a, b, width in segments:
            stroke3(ctx, cam, a, b, width, body, solid)
        for point in (shoulder, elbow, wrist):
            stroke3(ctx, cam, point - side * 0.022, point + side * 0.022, 0.026, joint, solid)
        stroke3(ctx, cam, wrist - direction * 0.03 + [0, 0, 0.03], wrist - direction * 0.012 + [0, 0, 0.03], 0.024, joint, solid)
        for a, b, width in fingers:
            stroke3(ctx, cam, a, b, width, body, solid)
    if wire * alpha > 0.003:
        for a, b, _width in [*segments, *fingers]:
            stroke3(ctx, cam, a, b, 3.0, CYAN, 0.9 * wire * alpha, world_width=False)
        for point in (ARM_BASE, shoulder, elbow, wrist):
            dot3(ctx, cam, point, 6, CYAN, wire * alpha)
    return wrist, tip


def draw_grid(ctx, cam: Camera, realness: float, alpha: float):
    if alpha <= 0.003:
        return
    color = mix(CYAN, (0.72, 0.74, 0.80), realness)
    extent, step = 0.9, 0.06
    count = int(extent / step)
    for index in range(-count, count + 1):
        value = index * step
        fade = max(0.0, 1 - abs(value) / extent) ** 1.5
        for a, b in (((value, -extent, 0), (value, extent, 0)), ((-extent, value, 0), (extent, value, 0))):
            pieces = 14
            for piece in range(pieces):
                p0 = np.array(a) + (np.array(b) - np.array(a)) * piece / pieces
                p1 = np.array(a) + (np.array(b) - np.array(a)) * (piece + 1) / pieces
                along = max(0.0, 1 - abs((piece + 0.5) / pieces * 2 - 1)) ** 1.2
                strength = alpha * fade * along * (0.34 - 0.2 * realness)
                if strength > 0.004:
                    stroke3(ctx, cam, p0, p1, 1.3, color, strength, world_width=False)


def ghost_box(ctx, cam: Camera, alpha: float, dash_phase: float):
    if alpha <= 0.003:
        return
    bx, by, bz = BASE
    corners = [np.array([x, y, z]) for x in (-bx / 2, bx / 2) for y in (-by / 2, by / 2) for z in (0, bz + 0.012)]
    ctx.set_dash([10, 9], dash_phase)
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(np.abs(corners[i] - corners[j]) > 1e-6) == 1:
                stroke3(ctx, cam, corners[i], corners[j], 2.4, INK, 0.7 * alpha, world_width=False)
    ctx.set_dash([])


def primitive(ctx, cam: Camera, center, size, alpha):
    if alpha <= 0.003:
        return
    sx, sy, sz = size
    corners = [np.array(center) + [x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (0, sz)]
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(np.abs(corners[i] - corners[j]) > 1e-6) == 1:
                stroke3(ctx, cam, corners[i], corners[j], 2.0, CYAN, 0.55 * alpha, world_width=False)


def cursor(ctx, x, y, alpha):
    if alpha <= 0.003:
        return
    ctx.save()
    ctx.translate(x, y)
    ctx.move_to(0, 0)
    for px, py in ((0, 30), (8, 23), (14, 36), (19, 34), (13, 21), (24, 21)):
        ctx.line_to(px, py)
    ctx.close_path()
    ctx.set_source_rgba(1, 1, 1, alpha)
    ctx.fill_preserve()
    ctx.set_source_rgba(0, 0, 0, 0.8 * alpha)
    ctx.set_line_width(2)
    ctx.stroke()
    ctx.restore()


def hand(ctx, x, y, alpha, outline: float):
    """A simple open hand reaching in from the right."""
    if alpha <= 0.003:
        return
    skin = (0.93, 0.80, 0.70)
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(-0.25)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    shapes = [((10, 0), (170, 8), 96), ((170, 8), (420, 30), 78)]       # palm, then the forearm
    shapes += [((-20, offset), (-128 - reach, offset * 1.25), 21)       # fingers pointing left
               for offset, reach in ((-37, 0), (-12, 24), (13, 20), (37, -8))]
    shapes.append(((20, -46), (-48, -96), 25))                          # thumb
    for (ax, ay), (bx, by), width in shapes:
        if outline > 0.003:
            ctx.set_source_rgba(*RED, 0.9 * outline * alpha)
            ctx.set_line_width(width + 12)
            ctx.move_to(ax, ay)
            ctx.line_to(bx, by)
            ctx.stroke()
    for (ax, ay), (bx, by), width in shapes:
        ctx.set_source_rgba(*skin, alpha)
        ctx.set_line_width(width)
        ctx.move_to(ax, ay)
        ctx.line_to(bx, by)
        ctx.stroke()
    ctx.restore()


def ring(ctx, x, y, radius, color, alpha, label, sublabel, pulse: float, ticks: int = 0, progress: float = 0.0):
    if alpha <= 0.003:
        return
    ctx.set_line_width(5)
    ctx.set_source_rgba(*color, 0.25 * alpha)
    ctx.arc(x, y, radius, 0, 2 * math.pi)
    ctx.stroke()
    if pulse > 0.003:
        ctx.set_source_rgba(*color, 0.5 * pulse * alpha)
        ctx.set_line_width(4)
        ctx.arc(x, y, radius + 26 * (1 - pulse), 0, 2 * math.pi)
        ctx.stroke()
        ctx.set_source_rgba(*color, 0.22 * pulse * alpha)
        ctx.arc(x, y, radius - 6, 0, 2 * math.pi)
        ctx.fill()
    if progress > 0.003:
        ctx.set_source_rgba(*color, alpha)
        ctx.set_line_width(5)
        ctx.arc(x, y, radius, -math.pi / 2, -math.pi / 2 + 2 * math.pi * progress)
        ctx.stroke()
    for index in range(ticks):
        angle = -math.pi / 2 + 2 * math.pi * index / max(ticks, 1)
        ctx.set_source_rgba(*color, alpha)
        ctx.arc(x + radius * math.cos(angle), y + radius * math.sin(angle), 5, 0, 2 * math.pi)
        ctx.fill()
    text(ctx, label, x + radius + 30, y - 4, 40, INK, alpha, "bold")
    text(ctx, sublabel, x + radius + 30, y + 34, 28, color, alpha, font=MONO)


def caption(ctx, t: float):
    for line in TIMELINE["lines"]:
        alpha = window(t, line["start"] - 0.12, line["end"] + 0.25, 0.18)
        if alpha <= 0.003:
            continue
        ctx.select_font_face(SANS, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(36)
        space = ctx.text_extents(" ").x_advance
        widths = [ctx.text_extents(entry["word"]).x_advance for entry in line["words"]]
        total = sum(widths) + space * (len(widths) - 1)
        x, y = (W - total) / 2, H - 78
        rounded(ctx, x - 30, y - 46, total + 60, 68, 34)
        ctx.set_source_rgba(0.02, 0.03, 0.06, 0.55 * alpha)
        ctx.fill()
        for entry, width in zip(line["words"], widths):
            spoken = ramp(t, entry["start"] - 0.04, 0.1)
            ctx.set_source_rgba(*mix((0.55, 0.58, 0.66), INK, spoken), alpha)
            ctx.move_to(x, y)
            ctx.show_text(entry["word"])
            x += width + space
        ctx.new_path()


def wordmark(ctx, x: float, y: float, alpha: float, reveal: float, dot_alpha: float = 1.0):
    """The focal dot followed by the product name, revealed left to right."""
    if dot_alpha > 0.003:
        ctx.set_source_rgba(*ACCENT, dot_alpha)
        ctx.arc(x, y - 38, 30, 0, 2 * math.pi)
        ctx.fill()
    if alpha <= 0.003:
        return
    ctx.save()
    ctx.rectangle(x + 40, y - 140, 1200 * reveal, 230)
    ctx.clip()
    text(ctx, "Object Scanner", x + 60, y, 124, INK, alpha, "bold")
    ctx.restore()


# ---------------------------------------------------------------- the film
LOOK_POSES = [(-0.12, -0.14, 0.16), (-0.16, 0.0, 0.185), (-0.12, 0.14, 0.16)]
REST_TIP = (-0.22, 0.0, 0.17)
STRIP = [(1700, 190 + 190 * index) for index in range(4)]


def tip_and_direction(t: float):
    """Where the gripper tip is and where it points, through the whole film."""
    look = [at("look", 4), at("look", 8), at("look", 9)]
    press = at("poke", 0) + 0.28
    pick = at("turn", 1)
    stop = at("stop", 1)
    centre = np.array([0.0, 0.0, 0.03])
    frames = [
        (0.0, (-0.20, 0.06, 0.20)), (at("hook2"), (-0.16, -0.06, 0.16)), (at("meet"), (-0.24, 0.0, 0.20)),
        (at("place") + 0.6, REST_TIP), (look[0] - 0.12, LOOK_POSES[0]), (look[0] + 0.25, LOOK_POSES[0]),
        (look[1] - 0.05, LOOK_POSES[1]), (look[1] + 0.1, LOOK_POSES[1]), (look[2] - 0.02, LOOK_POSES[2]),
        (look[2] + 0.35, LOOK_POSES[2]),
        (press - 0.35, (-0.045, 0.0, 0.115)), (press, (-0.045, 0.0, 0.066)), (press + 0.5, (-0.045, 0.0, 0.066)),
        (press + 1.0, (-0.045, 0.0, 0.14)),
        (pick - 0.1, (0.0, 0.0, 0.16)), (pick + 0.35, (0.0, 0.0, 0.035)), (at("turn", 3), (0.0, 0.0, 0.035)),
        (at("turn", 3) + 0.4, (0.0, 0.0, 0.10)), (at("turn", 8) + 0.5, (0.0, 0.0, 0.10)),
        (at("build") - 0.25, (0.0, 0.0, 0.035)), (at("build") + 0.5, (-0.20, 0.0, 0.20)),
        (at("slow"), (-0.22, 0.0, 0.19)), (at("slow", 4), (-0.22, 0.0, 0.19)),
        (at("fast"), (-0.14, 0.0, 0.17)), (stop, (-0.045, 0.0, 0.115)),
        (at("twin"), (-0.045, 0.0, 0.115)), (at("twin", 6), (-0.17, 0.0, 0.19)), (at("twin", 10) + 0.4, (0.0, 0.0, 0.10)),
        (at("close"), (0.0, 0.0, 0.13)), (DURATION, (-0.2, 0.0, 0.2)),
    ]
    tip = np.array([keys(t, [(time, value[axis]) for time, value in frames]) for axis in range(3)])
    aiming = window(t, at("look") + 0.2, at("poke") - 0.1, 0.5)
    toward = centre - tip
    toward = toward / np.linalg.norm(toward)
    direction = np.array([0.15, 0.0, -1.0]) * (1 - aiming) + toward * aiming
    return tip, direction


def render(t: float) -> cairo.ImageSurface:
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    ctx = cairo.Context(surface)
    cam = camera_at(t)

    # How "real" the world is: simulation in the hook and at the end, the table in between.
    realness = ramp(t, at("place") - 0.5, 0.9) * (1 - ramp(t, at("twin") - 0.3, 1.2))
    title = window(t, at("meet") - 0.1, at("place") + 0.25, 0.45)
    finale = ramp(t, at("close") - 0.1, 0.8)
    world = (1 - 0.92 * title) * (1 - finale)

    top, bottom = mix((0.03, 0.045, 0.085), (0.075, 0.08, 0.10), realness), mix((0.012, 0.018, 0.04), (0.03, 0.032, 0.045), realness)
    gradient = cairo.LinearGradient(0, 0, 0, H)
    gradient.add_color_stop_rgb(0, *top)
    gradient.add_color_stop_rgb(1, *bottom)
    ctx.set_source(gradient)
    ctx.paint()
    glow = cairo.RadialGradient(W / 2, H * 0.56, 60, W / 2, H * 0.56, 900)
    glow.add_color_stop_rgba(0, *mix(CYAN, (1.0, 0.9, 0.8), realness), 0.10)
    glow.add_color_stop_rgba(1, 0, 0, 0, 0)
    ctx.set_source(glow)
    ctx.paint()

    draw_grid(ctx, cam, realness, world)
    if realness * world > 0.003:
        rim = [cam.project((0.34 * math.cos(a) - 0.06, 0.34 * math.sin(a), 0.0))[:2] for a in np.linspace(0, 2 * math.pi, 48)]
        ctx.move_to(*rim[0])
        for point in rim[1:]:
            ctx.line_to(*point)
        ctx.close_path()
        ctx.set_source_rgba(1.0, 0.96, 0.9, 0.045 * realness * world)
        ctx.fill()

    # ---- the object's state
    exists = ramp(t, at("place", 1), 0.25) * (1 - ramp(t, at("close") + 0.5, 0.6))
    landing = at("place", 4)
    drop = 0.22 * (1 - ramp(t, at("place", 1), landing - at("place", 1))) ** 2
    squash = math.exp(-9 * max(0.0, t - landing)) * math.sin(22 * max(0.0, t - landing)) * 0.01 if t > landing else 0.0
    press = at("poke", 0) + 0.28
    lid = 15.0
    if t >= press - 0.2:
        lid = 15 * (1 - ramp(t, press - 0.2, 0.2))
    if t >= press + 0.5:
        lid = 15 * spring(t, press + 0.5, 5.0, 5.0)
    held = ramp(t, at("turn", 1) + 0.35, 0.2) * (1 - ramp(t, at("build") - 0.25, 0.2))
    tip, direction = tip_and_direction(t)
    lift = held * max(0.0, tip[2] - 0.035)
    yaw = math.pi * (ramp(t, at("turn", 5), at("turn", 8) - at("turn", 5)) - ramp(t, at("build") - 1.0, 0.7))
    if t >= at("twin"):
        flip = at("twin", 4)
        lid = 15 + 60 * window(t, flip, flip + 1.9, 0.5)
        sim_grab = ramp(t, at("twin", 10) + 0.4, 0.3) * (1 - finale)
        lift = sim_grab * max(0.0, tip[2] - 0.10) + 0.0
    position = np.array([0.0, 0.0, drop + lift + squash])

    wire = window(t, at("build", 7) - 0.15, at("build", 10) + 0.5, 0.3)
    solid = 1 - window(t, at("build", 7) - 0.1, at("build", 10) + 0.1, 0.3)
    texture = 1.0 if t < at("build", 7) else ramp(t, at("build", 10), 0.9)
    explode = 0.045 * window(t, at("build", 7), at("build", 10) + 0.3, 0.35)
    hinge_glow = max(window(t, at("poke", 5) - 0.05, at("turn") - 0.1, 0.25), window(t, at("build", 8), at("build", 10) + 0.4, 0.2))

    # ---- hook: a simulated world with a hole in it
    hook = (1 - ramp(t, at("meet") - 0.35, 0.4))
    primitive(ctx, cam, (0.22, 0.26, 0), (0.05, 0.05, 0.09), world * hook * ramp(t, 0.4, 0.8))
    primitive(ctx, cam, (0.26, -0.24, 0), (0.07, 0.04, 0.05), world * hook * ramp(t, 0.7, 0.8))
    primitive(ctx, cam, (-0.05, 0.36, 0), (0.035, 0.035, 0.13), world * hook * ramp(t, 1.0, 0.8))
    ghost = ramp(t, at("hook2", 6) - 0.1, 0.35) * hook
    ghost_box(ctx, cam, ghost * world, t * 22)
    if ghost > 0.003:
        gx, gy, _ = cam.project((0, 0, 0.11))
        text(ctx, "?", gx, gy, 64, INK, ghost * world * (0.6 + 0.4 * math.sin(t * 5) ** 2), "bold", anchor="center")
    by_hand = window(t, at("hook2", 8) - 0.1, at("meet") - 0.3, 0.2)
    if by_hand > 0.003:
        corner = cam.project((-BASE[0] / 2, -BASE[1] / 2, BASE[2] + 0.012))
        wobble = 16 * math.sin((t - at("hook2", 8)) * 5.5)
        cursor(ctx, corner[0] + wobble, corner[1] - wobble * 0.5, by_hand)
        dot3(ctx, cam, (-BASE[0] / 2, -BASE[1] / 2, BASE[2] + 0.012), 7, INK, by_hand)

    # ---- object and arm, drawn far to near
    arm_wire = 1 - realness
    arm_alpha = world * (1 - window(t, at("build") + 0.35, at("slow") + 0.05, 0.45))
    stopped = ramp(t, at("stop", 1), 0.12) * (1 - ramp(t, at("twin") - 0.2, 0.4))
    grip = 1.0
    grip = keys(t, [(0, 0.7), (press - 0.5, 1.0), (press - 0.3, 0.0), (press + 0.9, 0.0), (at("turn", 1) - 0.1, 1.0),
                    (at("turn", 1) + 0.4, 1.0), (at("turn", 1) + 0.6, 0.42), (at("build") - 0.2, 0.42), (at("build") + 0.1, 1.0),
                    (at("twin", 10) + 0.4, 1.0), (at("twin", 10) + 0.7, 0.42)])
    object_depth = cam.project(position + [0, 0, 0.03])[2]
    arm_depth = cam.project(tip)[2]

    def paint_object():
        if exists > 0.003:
            draw_object(ctx, cam, position, yaw, lid, solid=solid, wire=wire, texture=texture, explode=explode,
                        scale_alpha=exists * world)
            if hinge_glow > 0.003:
                a, b = hinge_points(position, yaw)
                stroke3(ctx, cam, a, b, 5.0, ACCENT, hinge_glow * world, world_width=False)
                hx, hy, _ = cam.project(b)
                text(ctx, "hinge", hx + 16, hy - 12, 26, ACCENT, hinge_glow * world, font=MONO)

    def paint_arm():
        if arm_alpha > 0.003:
            draw_arm(ctx, cam, tip, direction, grip, wire=arm_wire, alpha=arm_alpha, halo=stopped)

    for painter in ((paint_object, paint_arm) if object_depth > arm_depth else (paint_arm, paint_object)):
        painter()

    # ---- look: a view cone and a photo for each spoken cue; the far side adds a fourth
    cues = [at("look", 4), at("look", 8), at("look", 9), at("turn", 8) + 0.1]
    gather = at("build", 5)
    for index, cue in enumerate(cues):
        flash = window(t, cue - 0.05, cue + 0.5, 0.12)
        if flash > 0.003 and index < 3:
            tx, ty, _ = cam.project(tip)
            corners = [cam.project(point)[:2] for point in ((-0.06, -0.05, 0.0), (0.06, -0.05, 0.07), (0.06, 0.05, 0.07), (-0.06, 0.05, 0.0))]
            ctx.move_to(tx, ty)
            for corner in corners:
                ctx.line_to(*corner)
            ctx.close_path()
            ctx.set_source_rgba(1, 1, 1, 0.16 * flash)
            ctx.fill()
        if t < cue:
            continue
        travel = ramp(t, cue, 0.55)
        sx, sy, _ = cam.project(tip if index < 3 else position + [0, 0, 0.06])
        ex, ey = STRIP[index]
        x, y = sx + (ex - sx) * travel, sy + (ey - sy) * travel - 60 * math.sin(math.pi * travel)
        scale = 0.25 + 0.3 * travel
        alpha = 1.0
        if t >= gather:
            back = ramp(t, gather + 0.07 * index, 0.5)
            ox, oy, _ = cam.project(position + [0, 0, 0.04])
            x, y = ex + (ox - ex) * back, ey + (oy - ey) * back
            scale, alpha = 0.55 * (1 - 0.8 * back), 1 - back
        card(ctx, index, x, y, scale, alpha * world)

    # ---- build: name the parts
    parts = window(t, at("build", 7) + 0.1, at("build", 10) + 0.2, 0.2) * world
    if parts > 0.003:
        for label, point in (("lid", (-0.03, -0.05, 0.11)), ("base", (-0.06, -0.05, 0.02))):
            x, y, _ = cam.project(point)
            ctx.set_source_rgba(*CYAN, 0.8 * parts)
            ctx.set_line_width(2)
            ctx.move_to(x, y)
            ctx.line_to(x - 110, y - 36)
            ctx.stroke()
            text(ctx, label, x - 118, y - 30, 28, CYAN, parts, font=MONO, anchor="right")

    # ---- verify: the same view twice, real and model, with one sweep across both
    compare = window(t, at("verify") + 0.15, at("slow") - 0.3, 0.35)
    if compare > 0.003:
        ctx.set_source_rgba(0.01, 0.015, 0.03, 0.72 * compare)
        ctx.paint()
        sweep = keys(t, [(at("verify", 5), 0.0), (at("verify", 12) + 0.3, 1.0)])
        for side, (label, color, tint) in enumerate((("REAL", ACCENT, (1.0, 0.85, 0.7)), ("MODEL", CYAN, None))):
            px = 150 + side * 830 - (1 - compare) * (60 if side == 0 else -60)
            py, pw, ph = 190, 790, 620
            ctx.save()
            rounded(ctx, px, py, pw, ph, 26)
            ctx.set_source_rgba(*(mix((0.10, 0.09, 0.09), (0.05, 0.07, 0.11), side)), compare)
            ctx.fill_preserve()
            ctx.clip()
            view = Camera(232, 30, 0.52, (0.0, 0.0, 0.04), focal=1500)
            view.center = (px + pw / 2, py + ph / 2 + 30)
            draw_object(ctx, view, np.zeros(3), 0.0, 15.0, solid=1.0, wire=0.0 if side == 0 else 0.35,
                        texture=1.0, tint=tint, scale_alpha=compare)
            line_x = px + pw * sweep
            if 0.0 < sweep < 1.0:
                ctx.set_source_rgba(*color, 0.9)
                ctx.rectangle(line_x - 2, py, 4, ph)
                ctx.fill()
                ctx.set_source_rgba(*color, 0.10)
                ctx.rectangle(px, py, line_x - px, ph)
                ctx.fill()
            ctx.restore()
            spoken = ramp(t, at("verify", 5 if side == 0 else 9) - 0.05, 0.2)
            rounded(ctx, px, py, pw, ph, 26)
            ctx.set_source_rgba(*color, (0.25 + 0.75 * spoken) * compare)
            ctx.set_line_width(3 + 2 * spoken)
            ctx.stroke()
            text(ctx, label, px + 34, py + 58, 34, color, (0.45 + 0.55 * spoken) * compare, "bold", font=MONO, spacing=4)
        check = spring(t, LINE["verify"]["end"] + 0.15, 4.0, 7.0) * compare
        if check > 0.003:
            cx, cy = W / 2, 500
            ctx.set_source_rgba(0.02, 0.03, 0.06, min(1.0, check))
            ctx.arc(cx, cy, 62 * check, 0, 2 * math.pi)
            ctx.fill_preserve()
            ctx.set_source_rgba(*INK, min(1.0, check))
            ctx.set_line_width(5)
            ctx.stroke()
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            ctx.set_line_width(9)
            ctx.move_to(cx - 26 * check, cy + 2)
            ctx.line_to(cx - 6 * check, cy + 22 * check)
            ctx.line_to(cx + 28 * check, cy - 20 * check)
            ctx.stroke()

    # ---- slow plans, fast watches, fast stops
    duo = window(t, at("slow") + 0.1, at("twin") - 0.1, 0.35)
    if duo > 0.003:
        plan = ramp(t, at("slow", 4) - 0.05, 0.9)
        path = [np.array(p) for p in ((-0.22, 0.0, 0.19), (-0.14, 0.0, 0.17), (-0.045, 0.0, 0.115), (-0.045, 0.0, 0.07))]
        if plan > 0.003:
            ctx.set_dash([4, 12])
            shown = plan * (len(path) - 1)
            for index in range(len(path) - 1):
                part = min(1.0, max(0.0, shown - index))
                if part > 0:
                    stroke3(ctx, cam, path[index], path[index] + (path[index + 1] - path[index]) * part, 4.0, ACCENT,
                            0.9 * duo * (1 - 0.6 * stopped), world_width=False)
            ctx.set_dash([])
            for index, point in enumerate(path[1:], start=1):
                if shown >= index - 0.05:
                    dot3(ctx, cam, point, 8, ACCENT, duo * (1 - 0.6 * stopped))
        slow_pulse = window(t, at("slow", 4) - 0.05, at("slow", 4) + 0.9, 0.15)
        ring(ctx, 170, 760, 66, ACCENT, duo, "Slow model", "plans the move", slow_pulse, progress=plan)
        tick_times = [at("fast", 3), at("fast", 4), at("fast", 5), at("fast", 6)]
        fast_in = ramp(t, at("fast") + 0.1, 0.3)
        fast_pulse = max([math.exp(-7 * (t - tick)) if t >= tick else 0.0 for tick in tick_times] + [0.0])
        fast_color = mix(CYAN, RED, stopped)
        ticks = sum(t >= tick for tick in tick_times)
        ring(ctx, 170, 925, 44, fast_color, duo * fast_in, "Fast model", "stops the arm" if stopped > 0.5 else "watches every 2 s",
             max(fast_pulse, stopped), ticks=ticks)
        if fast_pulse > 0.02 and stopped < 0.5:
            ox, oy, _ = cam.project((0, 0, 0.04))
            ctx.set_source_rgba(*CYAN, 0.55 * fast_pulse * duo)
            ctx.set_line_width(3)
            rounded(ctx, ox - 150 - 30 * (1 - fast_pulse), oy - 120 - 30 * (1 - fast_pulse),
                    300 + 60 * (1 - fast_pulse), 240 + 60 * (1 - fast_pulse), 24)
            ctx.stroke()
        reach = ramp(t, at("stop") - 0.2, at("stop", 1) - at("stop") + 0.1) * (1 - ramp(t, at("twin") - 0.5, 0.5))
        if reach > 0.003:
            ox, oy, _ = cam.project((0.03, 0.0, 0.06))
            hand(ctx, ox + 190 + (1 - reach) * 900, oy - 6, duo, ramp(t, at("stop", 6), 0.25))
        if stopped > 0.003:
            wx, wy, _ = cam.project(tip)
            label_y = wy - 150
            rounded(ctx, wx - 215, label_y - 44, 430, 64, 32)
            ctx.set_source_rgba(*RED, 0.95 * stopped * duo)
            ctx.fill()
            text(ctx, "STOPPED · holding position", wx, label_y, 28, (1, 1, 1), stopped * duo, "bold", anchor="center")

    # ---- twin: the hole in the simulation is filled
    twin = window(t, at("twin", 4) - 0.1, at("close") - 0.2, 0.3)
    if twin > 0.003:
        lx, ly, _ = cam.project((-BASE[0] / 2, 0.0, 0.11))
        grab = window(t, at("twin", 4), at("twin", 4) + 1.9, 0.3)
        cursor(ctx, lx - 6, ly - 60 * grab - 6, twin * grab)
    section = max(hook * ramp(t, 0.3, 0.6), ramp(t, at("twin", 10) - 0.4, 0.4) * (1 - finale))
    text(ctx, "SIMULATION", 110, 128, 30, CYAN, 0.85 * section * (1 - title), "bold", font=MONO, spacing=6)

    # ---- the focal dot and the wordmark
    if title > 0.003:
        reveal = ramp(t, at("meet", 1) - 0.05, 0.6)
        wordmark(ctx, W / 2 - 480, H / 2 + 38, title * reveal, reveal, title)
        fall = ramp(t, at("place") + 0.05, 0.3)
        if fall > 0:
            ctx.set_source_rgba(*ACCENT, title)
            ctx.arc(W / 2 - 480, H / 2, 30 * (1 - fall), 0, 2 * math.pi)
            ctx.fill()
    if finale > 0.003:
        reveal = ramp(t, at("close", 0) + 0.15, 0.6)
        ox, oy, _ = cam.project(position + [0, 0, 0.04])
        dx, dy = W / 2 - 480, H / 2 - 38
        gather_dot = ramp(t, at("close") - 0.1, 0.7)
        ctx.set_source_rgba(*ACCENT, finale)
        ctx.arc(ox + (dx - ox) * gather_dot, oy + (dy - oy) * gather_dot, 30, 0, 2 * math.pi)
        ctx.fill()
        wordmark(ctx, dx, H / 2, finale * reveal, reveal, 0.0)
        text(ctx, "Real objects in.", dx + 62, H / 2 + 86, 50, ACCENT, finale * ramp(t, at("close", 2) - 0.05, 0.3))
        real_width = 392
        text(ctx, "Digital twins out.", dx + 62 + real_width, H / 2 + 86, 50, CYAN, finale * ramp(t, at("close", 5) - 0.05, 0.3))
        text(ctx, "SO-101 arm  ·  Hebbian RUA  ·  MuJoCo", W / 2, H - 150, 26, (0.6, 0.63, 0.7),
             finale * ramp(t, LINE["close"]["end"] + 0.1, 0.6), font=MONO, anchor="center")

    caption(ctx, t)

    fade = ramp(t, 0.0, 0.7) * (1 - ramp(t, DURATION - 1.1, 1.0))
    if fade < 0.997:
        ctx.set_source_rgba(0, 0, 0, 1 - fade)
        ctx.paint()
    return surface


def save_frame(index: int) -> None:
    render(index / FPS).write_to_png(str(ROOT / "frames" / f"f{index:05d}.png"))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "frames":
        total = int(DURATION * FPS)
        with Pool(13) as pool:
            for done, _ in enumerate(pool.imap_unordered(save_frame, range(total), chunksize=8)):
                if done % 300 == 0:
                    print(f"{done}/{total}", flush=True)
        print("frames:", total)
    else:
        times = [float(value) for value in sys.argv[2:]]
        columns = 4
        rows = -(-len(times) // columns)
        sheet = Image.new("RGB", (columns * 640, rows * 360))
        for index, time in enumerate(times):
            surface = render(time)
            pixels = np.frombuffer(surface.get_data(), np.uint8).reshape(H, W, 4)[:, :, [2, 1, 0]]
            sheet.paste(Image.fromarray(pixels).resize((640, 360), Image.LANCZOS), ((index % columns) * 640, (index // columns) * 360))
        sheet.save(ROOT / "frames" / f"sheet_{sys.argv[2]}.jpg", quality=88)
        print("sheet written")
