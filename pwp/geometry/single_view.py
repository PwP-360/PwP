# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Single perspective observation (``--image``): Pi3 input, frame-0 ERP observation and the single-view cloud.

Policy: keep the native aspect ratio, resize with the Pi3 loader's size rule so both sides are
multiples of 14 and the area is at most 255000 pixels, never pad with black, and send ONLY this
image to Pi3 (``[1, 3, H, W]``). The observation is placed in the ERP at ego yaw 0 (the ERP frame
is this camera), with a geometric coverage mask. Use a one-camera ``--rig_json`` or an explicit
``--hfov`` when supplied. Otherwise use the Pi3 estimate from ``estimate_hfov_deg``, with a
90-degree fallback if the estimate is unavailable.

The cloud is rebuilt by back-projecting Pi3's per-pixel depth ``z`` of the confident pixels along
the rays of the placement camera (``known_camera_cloud``), in Pi3's camera-0 world frame. This aligns
frame 0 of the rendered point cloud with the observation. The Pi3 estimate is recorded for comparison
with any supplied FOV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from PIL import Image

from .erp import RIG_ERP_SIZE
from .pi3_reconstruction import StillReconstruction
from .rigs import Rig, RigCamera, RigError, level_camera_rotation, project_rig_to_erp
from .views import images_to_pi3_tensor

PIXEL_LIMIT = 255000
PATCH_SIZE = 14
DEFAULT_HFOV_DEG = 90.0
HFOV_WARN_DEG = 15.0           # placement FOV vs the Pi3-implied FOV: warn above this difference (info)
MIN_HFOV_SAMPLES = 64          # confident off-centre pixels needed for an FOV estimate


def pi3_target_size(width: int, height: int, pixel_limit: int = PIXEL_LIMIT) -> tuple[int, int]:
    """(W, H) that the Pi3 image loader (``pi3.utils.basic.load_images_as_tensor``) gives a ``width x height`` image.

    The image is scaled at its own aspect ratio to an area of ``pixel_limit`` pixels; each side is then a
    whole number of 14-pixel patches (nearest). While the patch grid is still larger than ``pixel_limit``,
    one patch column is dropped if the grid is relatively wider than the scaled image, otherwise one row.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size {width}x{height}")
    factor = math.sqrt(pixel_limit / (width * height))
    scaled_w = width * factor
    scaled_h = height * factor
    scaled_aspect = scaled_w / scaled_h
    columns = round(scaled_w / PATCH_SIZE)
    rows = round(scaled_h / PATCH_SIZE)
    while columns * rows * PATCH_SIZE * PATCH_SIZE > pixel_limit:
        too_wide = columns / rows > scaled_aspect
        columns, rows = (columns - 1, rows) if too_wide else (columns, rows - 1)
    return PATCH_SIZE * max(columns, 1), PATCH_SIZE * max(rows, 1)


def resize_for_pi3(image: np.ndarray) -> np.ndarray:
    """RGB uint8 -> the Pi3 loader size (PIL LANCZOS; unchanged when already at that size)."""
    height, width = image.shape[:2]
    target = pi3_target_size(width, height)
    if target == (width, height):
        return image
    return np.asarray(Image.fromarray(image).resize(target, Image.Resampling.LANCZOS))


def pinhole_K(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Square-pixel K with the principal point at the image centre (pixel-centre convention)."""
    if not 0.0 < hfov_deg < 180.0:
        raise ValueError(f"hfov_deg must be in (0, 180), got {hfov_deg}")
    focal = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[focal, 0.0, width / 2.0 - 0.5], [0.0, focal, height / 2.0 - 0.5], [0.0, 0.0, 1.0]])


def scale_intrinsics(K: np.ndarray, size: tuple[int, int], new_size: tuple[int, int]) -> np.ndarray:
    """K of an image of ``size`` (W, H) resized to ``new_size`` (W, H), pixel-centre convention."""
    sx, sy = new_size[0] / size[0], new_size[1] / size[1]
    scaled = np.array(K, dtype=np.float64, copy=True)
    scaled[0, 0] *= sx
    scaled[1, 1] *= sy
    scaled[0, 2] = (scaled[0, 2] + 0.5) * sx - 0.5
    scaled[1, 2] = (scaled[1, 2] + 0.5) * sy - 0.5
    return scaled


def single_view_camera(image_size: tuple[int, int], hfov_deg: float = DEFAULT_HFOV_DEG,
                       camera: RigCamera | None = None) -> tuple[np.ndarray, tuple, float]:
    """(K at the original resolution, distortion, horizontal FOV in degrees) of the placement camera.

    ``camera`` (a one-camera ``--rig_json``) wins over ``hfov_deg``; otherwise a square-pixel pinhole with the
    principal point at the image centre (``pinhole_K``).
    """
    width, height = image_size
    if camera is not None:
        return np.asarray(camera.K, dtype=np.float64), tuple(camera.distortion), \
            math.degrees(2.0 * math.atan2(width / 2.0, camera.K[0, 0]))
    return pinhole_K(width, height, hfov_deg), (), float(hfov_deg)


def _undistort_normalized(x: np.ndarray, y: np.ndarray, distortion: tuple, iterations: int = 20):
    """Invert the radial k1k2k3 model of ``rigs.project_camera`` (fixed-point iteration)."""
    if not distortion:
        return x, y
    k1, k2, k3 = (float(k) for k in distortion)
    xu, yu = x.copy(), y.copy()
    for _ in range(iterations):
        r2 = xu * xu + yu * yu
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xu, yu = x / radial, y / radial
    return xu, yu


def known_camera_cloud(recon: StillReconstruction, K_pi3: np.ndarray, distortion: tuple = ()) -> StillReconstruction:
    """Rebuild a single-view cloud from Pi3's depth along the rays of the placement camera.

    For every pixel that became a cloud point (``recon.cloud_mask[0]``: the same confidence filter, the same
    view-major row-major order, so the colours still match), with Pi3's camera-frame depth ``z``:
    ``X = (u - cx) / fx * z``, ``Y = (v - cy) / fy * z`` (``K_pi3`` at the Pi3 input size; radial distortion of a
    ``--rig_json`` camera is inverted first), then mapped to Pi3's world frame with the camera-0 pose
    (``camera0_c2w``), the frame the renderer uses. ``local_points`` and ``conf`` stay Pi3's own outputs.
    """
    if recon.num_views != 1:
        raise ValueError(f"known_camera_cloud needs a single-view reconstruction, got {recon.num_views} views")
    keep = np.asarray(recon.cloud_mask[0], dtype=bool)
    height, width = keep.shape
    v, u = np.nonzero(keep)
    z = recon.local_points[0][keep][:, 2].astype(np.float64)
    K = np.asarray(K_pi3, dtype=np.float64)
    x, y = _undistort_normalized((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], distortion)
    local = np.stack([x * z, y * z, z], axis=1)
    c2w = np.asarray(recon.camera0_c2w, dtype=np.float64)
    world = local @ c2w[:3, :3].T + c2w[:3, 3]
    if world.shape[0] != recon.points.shape[0]:
        raise ValueError(f"cloud_mask selects {world.shape[0]} pixels but the cloud has {recon.points.shape[0]} points")
    if not np.isfinite(world).all():
        raise ValueError("Pi3 depth of a confident pixel is not finite")
    return replace(recon, points=np.ascontiguousarray(world, dtype=np.float32))


def pi3_single_view(image: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """The Pi3 input ``[1, 3, H, W]`` and the resized image Pi3 sees (independent of the FOV)."""
    pi3_image = resize_for_pi3(np.asarray(image))
    return images_to_pi3_tensor(pi3_image[None]), pi3_image


def check_single_view(image: np.ndarray, camera: RigCamera | None = None) -> None:
    """Raise for a non-RGB-uint8 image or a camera whose declared size differs from the image."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB uint8 [H, W, 3] image, got {image.dtype} {image.shape}")
    height, width = image.shape[:2]
    if camera is not None and (camera.width, camera.height) != (width, height):
        raise RigError(f"Camera {camera.id!r} declares {camera.width}x{camera.height}, image is {width}x{height}")


def estimate_hfov_deg(local_points: np.ndarray, confident: np.ndarray | None = None,
                      min_samples: int = MIN_HFOV_SAMPLES) -> float | None:
    """Horizontal FOV (degrees) implied by Pi3's camera-frame points of one view, or None.

    A pinhole with the principal point at the image centre maps a point to ``u - cx = fx * x / z``
    (``cx = (W - 1) / 2``, pixel centres at integer ``u``). Every confident pixel at least 5% of the
    width (and 2 px) from the centre column, with ``z > 0`` and the sign of ``x / z`` matching its side,
    gives one ``fx = (u - cx) / (x / z)``; the median is robust to outliers, and the FOV is
    ``2 atan((W / 2) / fx)``. None when fewer than ``min_samples`` pixels qualify.
    """
    points = np.asarray(local_points, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"local_points must be [H, W, 3], got {points.shape}")
    height, width = points.shape[:2]
    offset = np.arange(width, dtype=np.float64) - (width - 1) / 2.0
    offset = np.broadcast_to(offset[None, :], (height, width))
    x, z = points[..., 0], points[..., 2]
    usable = np.isfinite(x) & np.isfinite(z) & (z > 0) & (np.abs(offset) >= max(2.0, 0.05 * width))
    if confident is not None:
        usable &= np.asarray(confident, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        focal = offset / (x / z)
    usable &= np.isfinite(focal) & (focal > 0)
    if int(usable.sum()) < max(int(min_samples), 1):
        return None
    hfov = math.degrees(2.0 * math.atan((width / 2.0) / float(np.median(focal[usable]))))
    return hfov if 0.0 < hfov < 180.0 else None


@dataclass(frozen=True)
class SingleViewInput:
    pi3_input: torch.Tensor   # [1, 3, H, W] float32 in [0, 1]
    pi3_image: np.ndarray     # [H, W, 3] uint8 (what Pi3 sees)
    K_pi3: np.ndarray         # intrinsics of pi3_image
    erp: np.ndarray           # frame-0 ERP observation, uint8 [He, We, 3]
    erp_mask: np.ndarray      # bool [He, We], True = observed
    camera: RigCamera         # the observation's camera at ego yaw 0 (original resolution)
    hfov_deg: float


def prepare_single_view(image: np.ndarray, hfov_deg: float = DEFAULT_HFOV_DEG, camera: RigCamera | None = None,
                        erp_size: tuple[int, int] = RIG_ERP_SIZE) -> SingleViewInput:
    """Build the Pi3 input and ERP observation of one perspective image.

    ``camera`` (e.g. the only camera of a one-camera ``--rig_json``) supplies K and distortion;
    its orientation defines the ERP frame, so it is placed at ego yaw 0 at the origin.
    """
    image = np.asarray(image)
    check_single_view(image, camera)
    height, width = image.shape[:2]
    T = np.eye(4)
    T[:3, :3] = level_camera_rotation(0.0)
    if camera is None:
        camera = RigCamera("image", width, height, pinhole_K(width, height, hfov_deg), T, ())
    else:
        camera = RigCamera(camera.id, width, height, camera.K, T, camera.distortion)
        hfov_deg = math.degrees(2.0 * math.atan2(width / 2.0, camera.K[0, 0]))
    rig = Rig((camera,), camera.id)
    erp, erp_mask = project_rig_to_erp({camera.id: image}, rig, erp_size)
    pi3_image = resize_for_pi3(image)
    K_pi3 = scale_intrinsics(camera.K, (width, height), pi3_image.shape[1::-1])
    return SingleViewInput(images_to_pi3_tensor(pi3_image[None]), pi3_image, K_pi3, erp, erp_mask, camera,
                           float(hfov_deg))
