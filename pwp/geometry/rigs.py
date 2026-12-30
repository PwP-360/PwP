# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Multi-camera rigs (``--rig`` presets / ``--rig_json`` v1) and their common-center ERP projection.

rig_json v1 (strict; unknown keys are rejected)::

    {
      "schema_version": 1,
      "ego_axes": "forward-left-up", "camera_axes": "right-down-forward", "length_unit": "m",
      "center_camera": "<camera id>",
      "projection": {"type": "common_center_sphere", "center": "mean_camera_center" | [x, y, z],
                     "sphere_radius_m": 100.0, "blend": "winner" | "feather", "feather_px": 32.0},
      "cameras": [{"id": "...", "width": W, "height": H, "model": "pinhole",
                   "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                   "T_ego_from_camera": 4x4 (column vectors, metres),
                   "rectified": true  |  "distortion": {"model": "radial_k1k2k3", "coefficients": [k1, k2, k3]}}],
      "name": "...", "source": "...", "nominal": true|false, "revision": "...", "notes": "..."   (optional)
    }

K uses the OpenCV pixel convention (integer coordinates = pixel centres). ``projection`` is optional;
by default the projection sphere has a radius of 100 m and is centred at the mean camera centre.
Use winner blending with weight ``max(1e-4, cos^4 * clip(edge / 32 px))``.

Projection (``project_rig_to_erp``): every ERP pixel defines a point on a sphere of radius ``R``
around the common centre. Each camera looks at that point from its own centre. This is
exact for scene points at distance ``R`` and approximate elsewhere: a camera offset ``b`` from the
centre sees a point at distance ``d`` with an angular error of about ``b * |1/d - 1/R|`` radians
(parallax). Coverage comes from geometry only, so true black pixels inside coverage stay valid.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .erp import RIG_ERP_SIZE, ego_directions
from .views import VIEW_HFOV_DEG, VIEW_SIZE

SCHEMA_VERSION = 1
PRESET_DIR = Path(__file__).with_name("presets")
PRESETS = ("nuscenes6", "waymo5", "av2_ring7")
DISTORTION_MODELS = ("radial_k1k2k3",)
BLEND_MODES = ("winner", "feather")
DEFAULT_PROJECTION = {"type": "common_center_sphere", "center": "mean_camera_center",
                      "sphere_radius_m": 100.0, "blend": "winner", "feather_px": 32.0}
_TOP_REQUIRED = {"schema_version", "ego_axes", "camera_axes", "length_unit", "center_camera", "cameras"}
_TOP_OPTIONAL = {"projection", "name", "source", "nominal", "revision", "notes"}
_CAMERA_REQUIRED = {"id", "width", "height", "model", "K", "T_ego_from_camera"}
_CAMERA_OPTIONAL = {"rectified", "distortion", "notes", "ego_vehicle_boundary"}
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class RigError(ValueError):
    """Invalid rig description or rig images."""


@dataclass(frozen=True)
class RigCamera:
    id: str
    width: int
    height: int
    K: np.ndarray                    # [3, 3] float64
    T_ego_from_camera: np.ndarray    # [4, 4] float64
    distortion: tuple = ()           # () = rectified, else (k1, k2, k3)
    ego_vehicle_boundary: tuple[float, tuple[float, ...]] | None = None  # (sample_scale, rows; nan = none)

    @property
    def rotation(self) -> np.ndarray:
        return self.T_ego_from_camera[:3, :3]

    @property
    def center(self) -> np.ndarray:
        return self.T_ego_from_camera[:3, 3]

    def to_json(self) -> dict:
        entry = {"id": self.id, "width": self.width, "height": self.height, "model": "pinhole",
                 "K": self.K.tolist(), "T_ego_from_camera": self.T_ego_from_camera.tolist()}
        if self.distortion:
            entry["distortion"] = {"model": "radial_k1k2k3", "coefficients": list(self.distortion)}
        else:
            entry["rectified"] = True
        if self.ego_vehicle_boundary is not None:
            scale, rows = self.ego_vehicle_boundary
            entry["ego_vehicle_boundary"] = {"sample_scale": scale,
                                             "rows": [None if math.isnan(v) else v for v in rows]}
        return entry


@dataclass(frozen=True)
class Rig:
    cameras: tuple
    center_camera: str
    projection: dict = field(default_factory=lambda: dict(DEFAULT_PROJECTION))
    meta: dict = field(default_factory=dict)

    @property
    def ids(self) -> tuple:
        return tuple(camera.id for camera in self.cameras)

    def camera(self, camera_id: str) -> RigCamera:
        for camera in self.cameras:
            if camera.id == camera_id:
                return camera
        raise RigError(f"Unknown camera id {camera_id!r}; rig has {list(self.ids)}")

    def projection_center(self) -> np.ndarray:
        center = self.projection["center"]
        if isinstance(center, str):
            return np.mean([camera.center for camera in self.cameras], axis=0)
        return np.asarray(center, dtype=np.float64)

    def to_json(self) -> dict:
        data = {"schema_version": SCHEMA_VERSION, "ego_axes": "forward-left-up",
                "camera_axes": "right-down-forward", "length_unit": "m", "center_camera": self.center_camera,
                "projection": dict(self.projection), "cameras": [camera.to_json() for camera in self.cameras]}
        data.update(self.meta)
        return data


def _matrix(value, shape, where: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise RigError(f"{where} must be a numeric {shape[0]}x{shape[1]} matrix") from error
    if array.shape != shape:
        raise RigError(f"{where} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise RigError(f"{where} must contain only finite numbers")
    return array


def _positive_int(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RigError(f"{where} must be a positive integer, got {value!r}")
    return value


def _check_keys(entry: dict, required: set, optional: set, where: str) -> None:
    if not isinstance(entry, dict):
        raise RigError(f"{where} must be a JSON object")
    missing = required - entry.keys()
    unknown = entry.keys() - required - optional
    if missing:
        raise RigError(f"{where} is missing required keys {sorted(missing)}")
    if unknown:
        raise RigError(f"{where} has unknown keys {sorted(unknown)}")


def _parse_boundary(value, width: int, height: int, where: str):
    _check_keys(value, {"sample_scale", "rows"}, set(), where)
    scale, rows = value["sample_scale"], value["rows"]
    if type(scale) not in (int, float) or not 0 < scale <= 1:
        raise RigError(f"{where}.sample_scale must be a number in (0, 1], got {scale!r}")
    if (not isinstance(rows, list) or len(rows) != round(width * scale)
            or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in rows)):
        raise RigError(f"{where}.rows needs {round(width * scale)} finite numbers or nulls (one per column at sample_scale)")
    if all(v is None for v in rows):
        raise RigError(f"{where}.rows has no silhouette value")
    return float(scale), tuple(float("nan") if v is None else float(v) for v in rows)


def _parse_camera(entry: dict, index: int) -> RigCamera:
    where = f"cameras[{index}]"
    _check_keys(entry, _CAMERA_REQUIRED, _CAMERA_OPTIONAL, where)
    camera_id = entry["id"]
    if not isinstance(camera_id, str) or not _ID_PATTERN.match(camera_id):
        raise RigError(f"{where}.id must match {_ID_PATTERN.pattern}, got {camera_id!r}")
    where = f"camera {camera_id!r}"
    width = _positive_int(entry["width"], f"{where}.width")
    height = _positive_int(entry["height"], f"{where}.height")
    if entry["model"] != "pinhole":
        raise RigError(f"{where}.model must be 'pinhole', got {entry['model']!r}")
    K = _matrix(entry["K"], (3, 3), f"{where}.K")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise RigError(f"{where}.K focal lengths must be positive, got fx={K[0, 0]}, fy={K[1, 1]}")
    if K[0, 1] != 0 or K[1, 0] != 0 or not np.array_equal(K[2], [0.0, 0.0, 1.0]):
        raise RigError(f"{where}.K must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] (zero skew)")
    if not (-0.5 <= K[0, 2] <= width - 0.5 and -0.5 <= K[1, 2] <= height - 0.5):
        raise RigError(f"{where}.K principal point ({K[0, 2]}, {K[1, 2]}) lies outside the {width}x{height} image")
    T = _matrix(entry["T_ego_from_camera"], (4, 4), f"{where}.T_ego_from_camera")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise RigError(f"{where}.T_ego_from_camera last row must be [0, 0, 0, 1]")
    rotation = T[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise RigError(f"{where}.T_ego_from_camera rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise RigError(f"{where}.T_ego_from_camera rotation must be right-handed (det +1)")
    has_rectified = "rectified" in entry
    has_distortion = "distortion" in entry
    if has_rectified == has_distortion:
        raise RigError(f"{where} needs exactly one of 'rectified': true or 'distortion'")
    distortion: tuple = ()
    if has_rectified:
        if entry["rectified"] is not True:
            raise RigError(f"{where}.rectified must be true (use 'distortion' for raw images)")
    else:
        spec = entry["distortion"]
        _check_keys(spec, {"model", "coefficients"}, set(), f"{where}.distortion")
        if spec["model"] not in DISTORTION_MODELS:
            raise RigError(f"{where}.distortion.model {spec['model']!r} is unsupported; supported: "
                           f"{list(DISTORTION_MODELS)} or 'rectified': true")
        coefficients = _matrix([spec["coefficients"]], (1, 3), f"{where}.distortion.coefficients")[0]
        distortion = tuple(float(c) for c in coefficients)
    boundary = None
    if "ego_vehicle_boundary" in entry:
        boundary = _parse_boundary(entry["ego_vehicle_boundary"], width, height, f"{where}.ego_vehicle_boundary")
    return RigCamera(camera_id, width, height, K, T, distortion, boundary)


def _parse_projection(value) -> dict:
    projection = dict(DEFAULT_PROJECTION)
    if value is None:
        return projection
    _check_keys(value, set(), set(DEFAULT_PROJECTION), "projection")
    projection.update(value)
    if projection["type"] != "common_center_sphere":
        raise RigError(f"projection.type must be 'common_center_sphere', got {projection['type']!r}")
    center = projection["center"]
    if isinstance(center, str):
        if center != "mean_camera_center":
            raise RigError(f"projection.center must be 'mean_camera_center' or [x, y, z], got {center!r}")
    else:
        projection["center"] = _matrix([center], (1, 3), "projection.center")[0].tolist()
    for key in ("sphere_radius_m", "feather_px"):
        number = projection[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise RigError(f"projection.{key} must be a positive finite number, got {number!r}")
        projection[key] = float(number)
    if projection["blend"] not in BLEND_MODES:
        raise RigError(f"projection.blend must be one of {list(BLEND_MODES)}, got {projection['blend']!r}")
    return projection


def parse_rig(data: dict) -> Rig:
    """Validate a rig_json v1 object and return a :class:`Rig` (raises :class:`RigError`)."""
    _check_keys(data, _TOP_REQUIRED, _TOP_OPTIONAL, "rig_json")
    if data["schema_version"] != SCHEMA_VERSION or isinstance(data["schema_version"], bool):
        raise RigError(f"rig_json schema_version must be {SCHEMA_VERSION}, got {data['schema_version']!r}")
    for key, expected in (("ego_axes", "forward-left-up"), ("camera_axes", "right-down-forward"), ("length_unit", "m")):
        if data[key] != expected:
            raise RigError(f"rig_json {key} must be {expected!r}, got {data[key]!r}")
    cameras = data["cameras"]
    if not isinstance(cameras, list) or not cameras:
        raise RigError("rig_json cameras must be a non-empty list")
    parsed = tuple(_parse_camera(entry, index) for index, entry in enumerate(cameras))
    ids = [camera.id for camera in parsed]
    duplicates = sorted({camera_id for camera_id in ids if ids.count(camera_id) > 1})
    if duplicates:
        raise RigError(f"rig_json has duplicate camera ids {duplicates}")
    if data["center_camera"] not in ids:
        raise RigError(f"center_camera {data['center_camera']!r} is not one of the camera ids {ids}")
    if "nominal" in data and not isinstance(data["nominal"], bool):
        raise RigError("rig_json nominal must be true or false")
    for key in ("name", "source", "revision", "notes"):
        if key in data and not isinstance(data[key], str):
            raise RigError(f"rig_json {key} must be a string")
    meta = {key: data[key] for key in ("name", "source", "nominal", "revision", "notes") if key in data}
    return Rig(parsed, data["center_camera"], _parse_projection(data.get("projection")), meta)


def load_rig_json(path) -> Rig:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RigError(f"{path.name} is not valid JSON: {error}") from error
    return parse_rig(data)


def load_preset(name: str) -> Rig:
    if name not in PRESETS:
        raise RigError(f"Unknown rig preset {name!r}; choose one of {list(PRESETS)} or pass --rig_json")
    return load_rig_json(PRESET_DIR / f"{name}.json")


def level_camera_rotation(yaw_deg: float) -> np.ndarray:
    """``R_ego_from_camera`` of a level camera (right-down-forward) at ego yaw (left positive)."""
    psi = math.radians(yaw_deg)
    right = [math.sin(psi), -math.cos(psi), 0.0]
    down = [0.0, 0.0, -1.0]
    forward = [math.cos(psi), math.sin(psi), 0.0]
    return np.array([right, down, forward]).T


def nominal_camera(camera_id: str, yaw_deg: float, width: int, height: int, hfov_deg: float,
                   center_m=(0.0, 0.0, 0.0)) -> RigCamera:
    """Level square-pixel pinhole with principal point at the image centre (preset helper)."""
    focal = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    K = np.array([[focal, 0.0, width / 2.0 - 0.5], [0.0, focal, height / 2.0 - 0.5], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = level_camera_rotation(yaw_deg)
    T[:3, 3] = center_m
    return RigCamera(camera_id, int(width), int(height), K, T, ())


def _validate_images(rig: Rig, images: dict) -> dict:
    if not isinstance(images, dict):
        raise RigError("Rig images must be a dict mapping camera id -> RGB uint8 [H, W, 3] array")
    missing = sorted(set(rig.ids) - images.keys())
    unexpected = sorted(images.keys() - set(rig.ids))
    if missing or unexpected:
        raise RigError(f"Rig images do not match the rig cameras: missing={missing}, unexpected={unexpected}")
    checked = {}
    for camera in rig.cameras:
        image = np.asarray(images[camera.id])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise RigError(f"Image for {camera.id!r} must be RGB uint8 [H, W, 3], got {image.dtype} {image.shape}")
        if image.shape[:2] != (camera.height, camera.width):
            raise RigError(f"Image for {camera.id!r} is {image.shape[1]}x{image.shape[0]}, "
                           f"rig declares {camera.width}x{camera.height}")
        checked[camera.id] = np.ascontiguousarray(image)
    return checked


def project_camera(camera: RigCamera, points_ego: np.ndarray):
    """Project ego points ``[..., 3]`` into ``camera``; returns (u, v, valid, cos_to_axis) float32/bool."""
    rel = points_ego - camera.center.astype(np.float32)
    p = np.einsum("ij,...j->...i", camera.rotation.T.astype(np.float32), rel)
    u, v, valid = _project_pinhole(camera, p)
    cos_axis = np.maximum(0.0, p[..., 2] / np.maximum(np.linalg.norm(p, axis=-1), np.float32(1e-12)))
    return u, v, valid, cos_axis.astype(np.float32)


def _project_pinhole(camera: RigCamera, p: np.ndarray, *, unit_rays: bool = False):
    z = p[..., 2]
    in_front = z > (1e-5 if unit_rays else 1e-3)
    safe_z = np.where(in_front, z, np.float32(1.0))
    monotonic = True
    fx, fy, cx, cy = (np.float32(v) for v in (camera.K[0, 0], camera.K[1, 1], camera.K[0, 2], camera.K[1, 2]))
    if unit_rays and not camera.distortion:
        # Multiply before dividing when projecting rectified source rays.
        u = cx + fx * p[..., 0] / safe_z
        v = cy + fy * p[..., 1] / safe_z
    else:
        x = p[..., 0] / safe_z
        y = p[..., 1] / safe_z
        if camera.distortion:
            k1, k2, k3 = (np.float32(k) for k in camera.distortion)
            r2 = x * x + y * y
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            # Only the invertible branch (d(r * radial)/dr > 0) is sampled.
            monotonic = (1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2 + 7.0 * k3 * r2 * r2 * r2) > 0.0
            x = x * radial
            y = y * radial
        u = fx * x + cx
        v = fy * y + cy
    valid = (in_front & monotonic & (u >= 0.0) & (u <= camera.width - 1.0)
             & (v >= 0.0) & (v <= camera.height - 1.0))
    return u.astype(np.float32), v.astype(np.float32), valid


def _project_unit_rays(camera: RigCamera, rays: np.ndarray):
    p = np.einsum("ij,...j->...i", camera.rotation.T.astype(np.float32), rays)
    u, v, valid = _project_pinhole(camera, p, unit_rays=True)
    return u, v, valid, np.maximum(0.0, p[..., 2])


def project_rig_to_erp(images: dict, rig: Rig, erp_size: tuple[int, int] = RIG_ERP_SIZE):
    """Rig images (camera id -> RGB uint8) -> (ERP RGB uint8 ``[H,W,3]``, coverage mask bool ``[H,W]``).

    ERP column W/2 is ego forward (+x), positive ego yaw (left) toward column 0 (``erp.py``).
    The caller downsamples the default 2048x1024 result to 1024x512 (``erp.downsample_erp``).
    """
    images = _validate_images(rig, images)
    projection = rig.projection
    points = _erp_sphere_points(rig, erp_size)
    output, covered = _render_rig(images, rig, points, project_camera, projection["blend"], projection["feather_px"])
    return np.clip(np.rint(output), 0.0, 255.0).astype(np.uint8), covered


def _erp_sphere_points(rig: Rig, erp_size: tuple[int, int]) -> np.ndarray:
    width, height = (int(erp_size[0]), int(erp_size[1]))
    if width != 2 * height or height <= 0:
        raise RigError(f"ERP size must be 2:1, got {erp_size}")
    radius = np.float32(rig.projection["sphere_radius_m"])
    directions = ego_directions(width, height).astype(np.float32)
    return rig.projection_center().astype(np.float32) + radius * directions


def project_rig_to_view(images: dict, rig: Rig, yaw_deg: float, size: tuple[int, int] = VIEW_SIZE,
                        hfov_deg: float = VIEW_HFOV_DEG, *, masks: dict | None = None,
                        keep_uncovered: bool = False):
    """Render a level RGB view and its coverage using only the cameras' rotations.

    Camera validity masks remove pixels with invalid contributions. With
    ``keep_uncovered``, only those invalid contributions restrict validity.
    """
    images = _validate_images(rig, images)
    width, height = size
    if width <= 0 or height <= 0 or not math.isfinite(yaw_deg) or not 0 < hfov_deg < 180:
        raise RigError(f"Invalid view size, yaw or horizontal FOV: {size}, {yaw_deg}, {hfov_deg}")
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    xs = (np.arange(width, dtype=np.float32) + 0.5 - width / 2.0) / focal
    ys = (np.arange(height, dtype=np.float32) + 0.5 - height / 2.0) / focal
    right, down, forward = level_camera_rotation(yaw_deg).astype(np.float32).T
    rays = forward + xs[None, :, None] * right + ys[:, None, None] * down
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    blend = rig.projection.get("blend", DEFAULT_PROJECTION["blend"])
    feather = rig.projection.get("feather_px", DEFAULT_PROJECTION["feather_px"])
    output, covered = _render_rig(images, rig, rays, _project_unit_rays, blend, feather)
    if keep_uncovered:
        covered = np.ones_like(covered)
    if masks:
        # Test for invalid contributions before uint8 conversion so feather rounding cannot erode valid pixels.
        invalid_images = {}
        for camera_id, image in images.items():
            valid = masks.get(camera_id)
            if valid is None:
                invalid_images[camera_id] = np.zeros_like(image)
            else:
                invalid = (~np.asarray(valid, dtype=bool)).astype(np.uint8) * np.uint8(255)
                if invalid.shape != image.shape[:2]:
                    raise RigError(f"Validity mask for {camera_id!r} has shape {invalid.shape}, expected {image.shape[:2]}")
                invalid_images[camera_id] = np.repeat(invalid[..., None], 3, axis=-1)
        projected, _ = _render_rig(invalid_images, rig, rays, _project_unit_rays, blend, feather)
        covered &= projected[..., 0] == 0.0
    return np.clip(output, 0.0, 255.0).astype(np.uint8), covered


def _camera_weights(camera, u, v, valid, cos_axis, feather):
    boundary = np.minimum.reduce([u, v, camera.width - 1.0 - u, camera.height - 1.0 - v])
    edge = np.clip(boundary / np.float32(feather), 0.0, 1.0)
    return np.where(valid, np.maximum(np.float32(1e-4), cos_axis ** 4 * edge), 0.0).astype(np.float32)


def _render_rig(images, rig, geometry, project, blend, feather):
    height, width = geometry.shape[:2]
    accum = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    best = np.zeros((height, width), dtype=np.float32)
    for camera in rig.cameras:
        u, v, valid, cos_axis = project(camera, geometry)
        if not valid.any():
            continue
        weights = _camera_weights(camera, u, v, valid, cos_axis, feather)
        sampled = cv2.remap(images[camera.id], np.clip(u, 0.0, camera.width - 1.0),
                            np.clip(v, 0.0, camera.height - 1.0), interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        if blend == "winner":
            replace = weights > best
            accum[replace] = sampled[replace]
            best[replace] = weights[replace]
        else:
            accum += sampled * weights[..., None]
            weight_sum += weights
    if blend == "winner":
        covered = best > 0.0
        output = accum
    else:
        covered = weight_sum > 0.0
        output = np.zeros_like(accum)
        output[covered] = accum[covered] / weight_sum[covered, None]
    return output, covered
