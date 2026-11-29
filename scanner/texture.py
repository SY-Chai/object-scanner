"""Paint every Blender part with the real photos, projected through the known camera poses.

Each part has an automatic UV layout (scanner/blender_harness.py) and sits in the world
exactly where it was modelled, and every photo comes with its camera pose. So each
texel's 3D point can be projected into each photo. A depth render from the same camera,
of the model plus the arm posed as it was for that photo (scanner/occluders.py), says
whether the point is actually visible there and not hidden behind another part or the
gripper. Each texel takes its colour from the view that sees it most head-on; other views
that agree with it are blended in to reduce noise, while ones that disagree (slightly
misregistered, or glare) are left out so the texture stays sharp. Texels no photo saw
take the part's average seen colour.

The photos already carry the scene's shading, so the baked materials are partly
emissive: renders then look like the photos instead of shading them twice.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy import ndimage

from scanner import occluders
from scanner.robot import View

TEXEL_MM = 0.3  # target texel size on the surface
PACKING = 0.6  # share of the UV square that Smart UV Project fills
MINIMUM_SIZE, MAXIMUM_SIZE = 256, 2048
GRAZING_COSINE = 0.2  # skip views that see a surface more than ~78 degrees off head-on
VIEW_WEIGHT_POWER = 4  # how strongly head-on views outweigh oblique ones
DEPTH_TOLERANCE = 0.002  # metres between the point and the rendered surface
AGREEMENT_DISTANCE = 0.12  # RGB distance (0..1) from the best view's colour to blend a view in
PADDING_TEXELS = 4  # grow islands so texture filtering never reads the empty background
EMISSION = 0.6
ARM_MARGIN = 6  # render pixels around the arm's outline also count as hidden
# WHY: the real TPU fingers are bulkier than the arm model and the rendered arm can sit a
# few pixels off the photo's, so white claw leaked past a thin margin onto the object.
# The arm mask also takes in photo pixels near it that match the arm's own colour there.
ARM_GROW = True
ARM_GROW_BAND = 24  # render pixels beyond the rendered arm the grown mask may reach
ARM_COLOUR_DISTANCE = 0.16  # RGB distance (0..1) from the arm's median photo colour
MAXIMUM_SHIFT = 20  # render pixels the photo may sit from the recorded pose
EDGE_BLUR = 2.0
ALIGN_ARM_MARGIN = 6  # arm edges are not object edges: ignore photo gradients near the arm
ALIGN_MINIMUM_GAIN = 1.05  # keep the recorded pose unless a shift scores clearly better
GAIN_SAMPLE_SIZE = 256  # texture size used only to sample points for colour matching
GAIN_LIMITS = (0.6, 1.7)  # per-channel gain a photo may get to match the others
GAIN_MINIMUM_TEXELS = 200
CHUNK = 200_000  # texels blended at once: bounds memory at views x CHUNK samples


@dataclass
class TexturedPart:
    name: str
    file: Path
    seen_percent: float  # share of the surface area at least one photo saw

    def summary(self) -> dict:
        return {"texture": self.file.name, "surface_seen_percent": self.seen_percent}


@dataclass
class Surface:
    """The texels a part's triangles cover, with their world points and normals."""

    size: int
    rows: np.ndarray
    columns: np.ndarray
    points: np.ndarray  # (n, 3) metres
    normals: np.ndarray  # (n, 3) unit


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, texcoords, and per-triangle vertex and texcoord indices of a harness OBJ."""
    vertices, texcoords, face_vertices, face_texcoords = [], [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("vt "):
            texcoords.append([float(value) for value in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [corner.split("/") for corner in line.split()[1:]]
            face_vertices.append([int(corner[0]) - 1 for corner in corners])
            face_texcoords.append([int(corner[1]) - 1 for corner in corners])
    return (
        np.array(vertices), np.array(texcoords),
        np.array(face_vertices), np.array(face_texcoords),
    )


def texture_size(area_mm2: float) -> int:
    texels = np.sqrt(area_mm2 / PACKING) / TEXEL_MM
    size = 2 ** int(np.ceil(np.log2(max(texels, 1))))
    return int(min(max(size, MINIMUM_SIZE), MAXIMUM_SIZE))


def rasterize(obj: Path, size: int) -> Surface:
    vertices, texcoords, face_vertices, face_texcoords = read_obj(obj)
    rows, columns, points, normals = [], [], [], []
    for triangle, uv_triangle in zip(face_vertices, face_texcoords):
        corners = vertices[triangle]
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        length = np.linalg.norm(normal)
        if length == 0:
            continue
        # Texel centres: column = u * size, row = (1 - v) * size (image rows run down).
        uv = texcoords[uv_triangle]
        pixel = np.column_stack([uv[:, 0] * size - 0.5, (1 - uv[:, 1]) * size - 0.5])
        low = np.maximum(np.floor(pixel.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(pixel.max(axis=0)).astype(int), size - 1)
        if np.any(high < low):
            continue
        grid_columns, grid_rows = np.meshgrid(
            np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1)
        )
        samples = np.column_stack([grid_columns.ravel(), grid_rows.ravel()]).astype(float)
        a, b, c = pixel
        matrix = np.column_stack([b - a, c - a])
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        weights = np.linalg.solve(matrix, (samples - a).T).T
        barycentric = np.column_stack([1 - weights.sum(axis=1), weights])
        inside = np.all(barycentric >= -1e-3, axis=1)
        if not inside.any():
            continue
        barycentric = barycentric[inside]
        rows.append(samples[inside, 1].astype(int))
        columns.append(samples[inside, 0].astype(int))
        points.append(barycentric @ corners)
        normals.append(np.repeat((normal / length)[None], len(barycentric), axis=0))
    if not rows:
        return Surface(size, *(np.zeros((0,), int),) * 2, *(np.zeros((0, 3)),) * 2)
    return Surface(
        size, np.concatenate(rows), np.concatenate(columns),
        np.concatenate(points), np.concatenate(normals),
    )


@dataclass
class Camera:
    """A photo with its pose, intrinsics and renders of the model and arm from there."""

    image: np.ndarray  # (h, w, 3) float 0..1
    position: np.ndarray
    rotation: np.ndarray  # camera-to-world; the camera looks along -Z with +Y up
    depth: np.ndarray  # (dh, dw) metres along the view axis, model and arm
    blocked: np.ndarray  # (dh, dw) photo pixels on or next to the arm
    offset: np.ndarray  # photo pixels the object sits from where the recorded pose puts it
    fovy: float
    camera_name: str | None = None  # None: the wrist camera
    gain: np.ndarray | None = None  # per-channel colour gain matching it to the other photos

    def sample(self, points: np.ndarray, normals: np.ndarray):
        """Colours and weights of the points this photo sees; weight 0 where it does not."""
        local = (points - self.position) @ self.rotation  # world -> camera frame
        forward = -local[:, 2]
        weights = np.zeros(len(points))
        colours = np.zeros((len(points), 3))
        ahead = forward > 1e-4
        if not ahead.any():
            return colours, weights
        towards = self.position - points
        towards /= np.linalg.norm(towards, axis=1, keepdims=True)
        cosine = np.einsum("ij,ij->i", normals, towards)
        height, width = self.image.shape[:2]
        depth_height, depth_width = self.depth.shape
        focal = (height / 2) / np.tan(np.radians(self.fovy) / 2)
        safe_forward = np.where(ahead, forward, 1.0)
        column = width / 2 + focal * local[:, 0] / safe_forward
        row = height / 2 - focal * local[:, 1] / safe_forward
        depth_column = np.clip((column * depth_width / width).astype(int), 0, depth_width - 1)
        depth_row = np.clip((row * depth_height / height).astype(int), 0, depth_height - 1)
        rendered = self.depth[depth_row, depth_column]
        # Where the recorded pose puts the point (column, row), and where the photo has it.
        photo_column, photo_row = column + self.offset[0], row + self.offset[1]
        in_frame = (
            ahead & (photo_column >= 0) & (photo_column < width - 1)
            & (photo_row >= 0) & (photo_row < height - 1)
        )
        blocked = self.blocked[
            np.clip((photo_row * depth_height / height).astype(int), 0, depth_height - 1),
            np.clip((photo_column * depth_width / width).astype(int), 0, depth_width - 1),
        ]
        visible = (
            in_frame
            & ~blocked
            & (cosine > GRAZING_COSINE)
            & (np.abs(rendered - forward) < DEPTH_TOLERANCE + 0.01 * forward)
        )
        if not visible.any():
            return colours, weights
        colours[visible] = bilinear(self.image, photo_column[visible], photo_row[visible])
        if self.gain is not None:
            colours[visible] = np.clip(colours[visible] * self.gain, 0.0, 1.0)
        weights[visible] = cosine[visible] ** VIEW_WEIGHT_POWER / forward[visible] ** 2
        return colours, weights


def bilinear(image: np.ndarray, column: np.ndarray, row: np.ndarray) -> np.ndarray:
    left, top = np.floor(column).astype(int), np.floor(row).astype(int)
    dx, dy = (column - left)[:, None], (row - top)[:, None]
    return (
        image[top, left] * (1 - dx) * (1 - dy)
        + image[top, left + 1] * dx * (1 - dy)
        + image[top + 1, left] * (1 - dx) * dy
        + image[top + 1, left + 1] * dx * dy
    )


def align(photo: np.ndarray, object_ids: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """Shift (columns, rows) that best lines the model's edges up with the photo's.

    Recorded camera poses can be off by millimetres, which moves the object several pixels
    in the photo; uncorrected, colours from beside an edge get painted onto the wrong face.
    The model's edges are its outline and part boundaries in the segmentation render; the
    photo's are its brightness gradients away from the arm. Only a shift is fitted: edge
    correlation cannot tell a larger object from a closer one reliably.
    """
    model_edges = np.zeros(object_ids.shape)
    for axis in (0, 1):
        changed = np.diff(object_ids, axis=axis) != 0
        touches_object = (
            np.maximum(object_ids[:-1], object_ids[1:]) if axis == 0
            else np.maximum(object_ids[:, :-1], object_ids[:, 1:])
        ) >= 0
        edge = changed & touches_object
        if axis == 0:
            model_edges[:-1] += edge
        else:
            model_edges[:, :-1] += edge
    if not model_edges.any():
        return np.zeros(2)
    grey = photo.mean(axis=2)
    photo_edges = np.hypot(ndimage.sobel(grey, axis=0), ndimage.sobel(grey, axis=1))
    photo_edges[ndimage.binary_dilation(blocked, iterations=ALIGN_ARM_MARGIN)] = 0
    model_edges = ndimage.gaussian_filter(np.minimum(model_edges, 1), EDGE_BLUR)
    photo_edges = ndimage.gaussian_filter(photo_edges, EDGE_BLUR)
    # Circular cross-correlation; entry (dy, dx) scores the photo shifted by (dy, dx).
    score = np.fft.ifft2(np.fft.fft2(photo_edges) * np.conj(np.fft.fft2(model_edges))).real
    height, width = score.shape
    shifts = np.arange(-MAXIMUM_SHIFT, MAXIMUM_SHIFT + 1)
    window = score[np.ix_(shifts % height, shifts % width)]
    row, column = np.unravel_index(window.argmax(), window.shape)
    if window[row, column] < ALIGN_MINIMUM_GAIN * score[0, 0]:
        return np.zeros(2)
    return np.array([shifts[column], shifts[row]], float)


def cameras(
    model: mujoco.MjModel, data: mujoco.MjData, views: list[View], fovy: float, arm: bool
) -> list[Camera]:
    """Render the model (at its modelled pose) and the posed arm from every view."""
    from scanner.model import _frame_size

    arm_geoms = np.array([model.body(model.geom_bodyid[geom]).name.startswith(
        occluders.ARM_PREFIX) for geom in range(model.ngeom)] + [False])
    table = model.geom("scanner_table").id
    result = []
    by_size: dict[tuple[int, int], list[View]] = {}
    for view in views:
        by_size.setdefault(_frame_size(view.image), []).append(view)
    for (width, height), group in by_size.items():
        with mujoco.Renderer(model, height, width) as renderer:
            for view in group:
                if arm and not occluders.pose_arm(model, data, view):
                    occluders.hide_arm(model, data)
                renderer.update_scene(data, camera=f"view_{view.id}")
                renderer.enable_depth_rendering()
                depth = renderer.render().copy()
                renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering()
                segmentation = renderer.render()
                renderer.disable_segmentation_rendering()
                ids = np.where(segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, segmentation[..., 0], -1)
                on_arm = arm_geoms[ids]  # -1 indexes the trailing False
                object_ids = np.where(on_arm | (ids == table), -1, ids)
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, np.asarray(view.camera_quaternion_wxyz, float))
                photo = Image.open(view.image).convert("RGB")
                small = np.asarray(photo.resize((width, height)), float) / 255
                blocked = arm_mask(small, on_arm)
                result.append(
                    Camera(
                        image=np.asarray(photo, float) / 255,
                        position=np.asarray(view.camera_position, float),
                        rotation=rotation.reshape(3, 3),
                        depth=depth,
                        blocked=blocked,
                        offset=align(small, object_ids, on_arm) * photo.size[0] / width,
                        fovy=view.fovy or fovy,
                        camera_name=view.camera,
                    )
                )
    return result


def arm_mask(photo: np.ndarray, on_arm: np.ndarray) -> np.ndarray:
    """Photo pixels showing the arm: the rendered arm, grown into neighbouring pixels of the
    arm's own colour (the real fingers are bulkier than the model and may sit a few pixels
    off), plus a margin."""
    if not on_arm.any():
        return on_arm
    grown = on_arm
    if ARM_GROW:
        core = ndimage.binary_erosion(on_arm, iterations=2)
        core = core if core.sum() > 50 else on_arm
        colour = np.median(photo[core], axis=0)
        similar = np.linalg.norm(photo - colour, axis=2) < ARM_COLOUR_DISTANCE
        band = ndimage.binary_dilation(on_arm, iterations=ARM_GROW_BAND)
        labels, _count = ndimage.label((band & similar) | on_arm)
        grown = np.isin(labels, np.unique(labels[on_arm]))
    return ndimage.binary_dilation(grown, iterations=ARM_MARGIN)


def consensus(colours: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per texel, the colour the photos agree on most: each view's colour scores the
    summed weight of the views within AGREEMENT_DISTANCE of it.

    WHY: taking the single most head-on view let one wrong photo (the mat or claw beside a
    slightly misplaced model, a sagging held object) paint whole patches; with several
    views on a texel, the majority now outvotes it."""
    support = np.full(weights.shape, -1.0, np.float32)
    for view in range(len(colours)):
        near = np.linalg.norm(colours - colours[view][None], axis=2) < AGREEMENT_DISTANCE
        support[view] = np.where(weights[view] > 0, (weights * near).sum(axis=0), -1.0)
    # Ties (e.g. one view only) fall back to the most head-on view.
    support += weights * 1e-6
    return colours[support.argmax(axis=0), np.arange(weights.shape[1])]


def match_colours(parts_: list[Path], cameras_: list[Camera]) -> None:
    """Give each photo a per-channel gain so the same surface has the same colour in every
    photo (the wrist camera's white balance differs from the fixed camera's). The fixed
    cameras, when present, keep their colours and the rest are matched to them."""
    points, normals = [], []
    for obj in parts_:
        surface = rasterize(obj, GAIN_SAMPLE_SIZE)
        points.append(surface.points)
        normals.append(surface.normals)
    if not points or not sum(len(chunk) for chunk in points):
        return
    points, normals = np.concatenate(points), np.concatenate(normals)
    for _round in range(2):
        samples = [camera.sample(points, normals) for camera in cameras_]
        weights = np.stack([weight for _, weight in samples])
        colours = np.stack([colour for colour, _ in samples])
        shared = (weights > 0).sum(axis=0) >= 2
        target = consensus(colours, weights)
        for camera, colour, weight in zip(cameras_, colours, weights, strict=True):
            mask = shared & (weight > 0)
            if mask.sum() < GAIN_MINIMUM_TEXELS:
                continue
            ratio = np.median(target[mask], axis=0) / np.maximum(np.median(colour[mask], axis=0), 0.02)
            current = camera.gain if camera.gain is not None else np.ones(3)
            camera.gain = np.clip(current * ratio, *GAIN_LIMITS)
    fixed = [camera.gain for camera in cameras_ if camera.camera_name and camera.gain is not None]
    if fixed:
        anchor = np.median(np.stack(fixed), axis=0)
        for camera in cameras_:
            if camera.gain is not None:
                camera.gain = np.clip(camera.gain / anchor, *GAIN_LIMITS)


def blend(
    points: np.ndarray, normals: np.ndarray, cameras_: list[Camera]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-texel colour and whether any photo saw it."""
    samples = [camera.sample(points, normals) for camera in cameras_]
    weights = np.stack([weight for _, weight in samples])  # (views, texels)
    colours = np.stack([colour for colour, _ in samples])  # (views, texels, 3)
    seen = weights.max(axis=0) > 0
    best = consensus(colours, weights)
    agree = np.linalg.norm(colours - best[None], axis=2) < AGREEMENT_DISTANCE
    kept = weights * agree
    total = kept.sum(axis=0)
    colour = best.copy()
    colour[seen] = (colours * kept[..., None]).sum(axis=0)[seen] / total[seen, None]
    return colour, seen


def pad(image: np.ndarray, filled: np.ndarray, iterations: int) -> np.ndarray:
    """Grow filled texels outward so filtering at island edges reads real colour."""
    image, filled = image.copy(), filled.copy()
    for _ in range(iterations):
        grown_sum = np.zeros_like(image)
        grown_count = np.zeros(filled.shape)
        for shift_row, shift_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = np.roll(filled, (shift_row, shift_column), axis=(0, 1))
            grown_sum += np.roll(image, (shift_row, shift_column), axis=(0, 1)) * shifted[..., None]
            grown_count += shifted
        new = ~filled & (grown_count > 0)
        image[new] = grown_sum[new] / grown_count[new, None]
        filled |= new
    return image


def bake_part(
    name: str, obj: Path, area_mm2: float, cameras_: list[Camera], output: Path
) -> TexturedPart:
    surface = rasterize(obj, texture_size(area_mm2))
    size = surface.size
    image = np.zeros((size, size, 3))
    filled = np.zeros((size, size), bool)
    seen_percent = 0.0
    if len(surface.points):
        chunks = [
            blend(surface.points[start : start + CHUNK], surface.normals[start : start + CHUNK], cameras_)
            for start in range(0, len(surface.points), CHUNK)
        ]
        colour = np.concatenate([chunk[0] for chunk in chunks])
        seen = np.concatenate([chunk[1] for chunk in chunks])
        fallback = colour[seen].mean(axis=0) if seen.any() else np.full(3, 0.5)
        colour[~seen] = fallback
        image[surface.rows, surface.columns] = colour
        filled[surface.rows, surface.columns] = True
        seen_percent = round(100 * float(seen.mean()), 1)
        image = pad(image, filled, PADDING_TEXELS)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.png"
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)
    return TexturedPart(name, path, seen_percent)


def bake(
    model_path: Path, build, views: list[View], fovy: float, output: Path
) -> dict[str, TexturedPart]:
    """Bake a photo texture for every part the assembled model uses."""
    from scanner.model import _add_cameras, _add_stage, load_spec

    spec = load_spec(model_path)
    _add_stage(spec)
    _add_cameras(spec, views, fovy)
    arm = occluders.add_arm(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # joints at their ref: the pose the parts were modelled in
    used = {
        model.mesh(int(model.geom_dataid[geom])).name
        for geom in range(model.ngeom)
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
    }
    cameras_ = cameras(model, data, views, fovy, arm)
    match_colours(
        [part.visual for name, part in build.parts.items() if name in used], cameras_
    )
    return {
        name: bake_part(name, part.visual, part.area_mm2, cameras_, output)
        for name, part in build.parts.items()
        if name in used
    }


def apply(model_path: Path, textures: dict[str, TexturedPart]) -> None:
    """Give each part geom a material with its baked texture, rewriting the model file."""
    spec = mujoco.MjSpec.from_file(str(model_path))
    for name, textured in textures.items():
        texture = spec.add_texture(
            name=f"{name}__photo", type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(textured.file.resolve()),
        )
        material = spec.add_material(name=f"{name}__photo", emission=EMISSION, specular=0.0, shininess=0.0)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
        for geom in spec.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.meshname == name:
                geom.material = material.name
                geom.rgba = [1, 1, 1, 1]
    model_path.write_text(spec.to_xml())
