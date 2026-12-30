# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Equirectangular (ERP) coordinate conventions.

Axes
    camera: right-down-forward (Pi3 / OpenCV); the ERP frame is camera 0 at yaw 0.
    ego:    forward-left-up (metres for rigs); ego yaw is positive toward ego LEFT.
    camera0 <- ego:  x_cam = -y_ego, y_cam = -z_ego, z_cam = x_ego.

ERP pixels (W x H, integer coordinates = pixel centres, the ``cv2.remap`` convention)
    lon = 2*pi*u/W - pi    lon > 0 is toward camera RIGHT; the forward ray is column u = W/2
    lat = pi/2 - pi*v/H    lat > 0 is up; row 0 is the zenith edge
    ego yaw = -lon         ego left (+90 deg) is column W/4, ego right is 3W/4, back is column 0
The renderer uses ``u = (atan2(x, z) + pi) / (2 pi) * W``. The ERP sampler uses
``map_x = (lon / 2pi + 0.5) * W``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

ERP_SIZE = (1024, 512)  # (width, height) of the ERP given to Cosmos and of the PCD video
RIG_ERP_SIZE = (2048, 1024)  # intermediate ERP of a rig / single view before the caller downsamples

# Rotation mapping ego (forward-left-up) vectors into camera-0 (right-down-forward) vectors.
R_CAM0_FROM_EGO = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])

_INTERPOLATION = {"bilinear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}


def pixel_to_lonlat(u, v, width: int, height: int):
    """ERP pixel coordinates (pixel centres at integers) -> (lon, lat) radians."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return 2.0 * math.pi * u / width - math.pi, math.pi / 2.0 - math.pi * v / height


def lonlat_to_pixel(lon, lat, width: int, height: int):
    """(lon, lat) radians -> continuous ERP pixel coordinates (u in [0, W), wrapped)."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    u = np.mod((lon + math.pi) / (2.0 * math.pi) * width, width)
    v = (math.pi / 2.0 - lat) / math.pi * height
    return u, v


def lonlat_to_ray(lon, lat) -> np.ndarray:
    """(lon, lat) -> unit ray in camera-0 axes (right, down, forward)."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    return np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], axis=-1)


def ray_to_lonlat(ray):
    """Camera-0 ray (any length) -> (lon, lat), the renderer's atan2(x, z) / asin convention."""
    ray = np.asarray(ray, dtype=np.float64)
    norm = np.linalg.norm(ray, axis=-1)
    lon = np.arctan2(ray[..., 0], ray[..., 2])
    lat = -np.arcsin(np.clip(ray[..., 1] / norm, -1.0, 1.0))
    return lon, lat


def pixel_to_ray(u, v, width: int, height: int) -> np.ndarray:
    return lonlat_to_ray(*pixel_to_lonlat(u, v, width, height))


def ray_to_pixel(ray, width: int, height: int):
    return lonlat_to_pixel(*ray_to_lonlat(ray), width, height)


def ego_yaw_to_column(yaw_deg: float, width: int) -> float:
    """Continuous ERP column of a level ego direction (ego yaw positive toward the left)."""
    return float(lonlat_to_pixel(-math.radians(yaw_deg), 0.0, width, 2)[0])


def ego_directions(width: int, height: int) -> np.ndarray:
    """Unit ego-frame (forward-left-up) ray of every ERP pixel centre, float64 ``[H, W, 3]``."""
    lon, lat = pixel_to_lonlat(np.arange(width)[None, :], np.arange(height)[:, None], width, height)
    yaw = -lon
    cos_lat = np.cos(lat)
    return np.stack(np.broadcast_arrays(cos_lat * np.cos(yaw), cos_lat * np.sin(yaw), np.sin(lat)), axis=-1)


def view_rotation(yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """``R_cam0_from_view`` (both right-down-forward) of a view at ego yaw / pitch (up positive).

    Apply yaw first, then pitch about the camera-0 x axis.
    The pipeline only uses pitch 0.
    """
    psi = math.radians(yaw_deg)
    phi = math.radians(pitch_deg)
    yaw = np.array([[math.cos(psi), 0.0, -math.sin(psi)], [0.0, 1.0, 0.0], [math.sin(psi), 0.0, math.cos(psi)]])
    pitch = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(phi), -math.sin(phi)], [0.0, math.sin(phi), math.cos(phi)]])
    return pitch @ yaw


def perspective_focal(width: int, hfov_deg: float) -> float:
    """Focal length in pixels of a square-pixel pinhole view with horizontal FOV ``hfov_deg``."""
    return (width / 2) / np.tan(np.deg2rad(float(hfov_deg)) / 2)


# Cast scalar factors to float32 by default so the sampling grid uses float32 arithmetic.
LEGACY_NUMPY1_FLOAT32 = True


def erp_to_perspective(erp: np.ndarray, yaw_deg: float, pitch_deg: float = 0.0, hfov_deg: float = 90.0,
                       size: tuple[int, int] = (616, 406), interp: str = "bilinear",
                       legacy_float32: bool | None = None) -> np.ndarray:
    """Cut a level pinhole view out of an ERP image (``[H,W,C]`` or ``[H,W]`` uint8).

    ``yaw_deg`` is ego yaw (positive toward ego left), ``pitch_deg`` positive is up.
    Negate ego yaw and pitch to obtain sampling angles that are positive to the right and down.
    Remap with bilinear interpolation and wrap across the longitude seam. Use
    ``interp='nearest'`` for masks. Setting ``legacy_float32=False`` leaves scalar
    promotion to NumPy.
    """
    if interp not in _INTERPOLATION:
        raise ValueError(f"interp must be one of {sorted(_INTERPOLATION)}, got {interp!r}")
    erp = np.asarray(erp)
    if erp.dtype != np.uint8 or erp.ndim not in (2, 3):
        raise ValueError(f"Expected a uint8 [H, W] or [H, W, C] ERP image, got {erp.dtype} {erp.shape}")
    equi_h, equi_w = erp.shape[:2]
    if equi_w != 2 * equi_h:
        raise ValueError(f"ERP must be 2:1, got {equi_w}x{equi_h}")
    width, height = (int(size[0]), int(size[1]))
    if width <= 0 or height <= 0 or not 0.0 < float(hfov_deg) < 180.0:
        raise ValueError(f"Invalid view size {size} or hfov {hfov_deg}")
    legacy = LEGACY_NUMPY1_FLOAT32 if legacy_float32 is None else bool(legacy_float32)
    f32 = np.float32 if legacy else (lambda value: value)
    yaw = np.deg2rad(-float(yaw_deg))      # sampling yaw is positive toward the right
    pitch = np.deg2rad(-float(pitch_deg))  # sampling pitch is positive toward the ground

    x = np.arange(width, dtype=np.float32) + 0.5 - width / 2
    y = np.arange(height, dtype=np.float32) + 0.5 - height / 2
    xx, yy = np.meshgrid(x, y)
    focal = f32(perspective_focal(width, hfov_deg))
    dirs = np.stack([xx / focal, -yy / focal, np.ones_like(xx)], axis=-1)  # x right, y up, z forward
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    cos_yaw, sin_yaw = f32(np.cos(yaw)), f32(np.sin(yaw))
    x_yaw = cos_yaw * dirs[..., 0] + sin_yaw * dirs[..., 2]
    y_yaw = dirs[..., 1]
    z_yaw = -sin_yaw * dirs[..., 0] + cos_yaw * dirs[..., 2]
    cos_pitch, sin_pitch = f32(np.cos(pitch)), f32(np.sin(pitch))
    x_rot = x_yaw
    y_rot = cos_pitch * y_yaw - sin_pitch * z_yaw
    z_rot = sin_pitch * y_yaw + cos_pitch * z_yaw

    lon = np.arctan2(x_rot, z_rot)
    lat = np.arcsin(np.clip(y_rot, -1.0, 1.0))
    map_x = (((lon / (2 * np.pi)) + 0.5) * equi_w).astype(np.float32)
    map_y = ((0.5 - lat / np.pi) * equi_h).astype(np.float32)
    return cv2.remap(np.ascontiguousarray(erp), map_x, map_y, interpolation=_INTERPOLATION[interp],
                     borderMode=cv2.BORDER_WRAP)


def normalize_erp(image: np.ndarray, size: tuple[int, int] = ERP_SIZE) -> np.ndarray:
    """User ERP -> ``size`` (default 1024x512) RGB uint8.

    Resize a 2:1 ERP to ``size`` with ``cv2.INTER_AREA``. If it already has that size,
    return it unchanged.
    """
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB uint8 [H, W, 3] ERP image, got {image.dtype} {image.shape}")
    height, width = image.shape[:2]
    if width != 2 * height:
        raise ValueError(f"ERP input must be exactly 2:1 (width = 2 x height), got {width}x{height}")
    if (width, height) == tuple(size):
        return image
    return cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)


def downsample_erp(erp: np.ndarray, mask: np.ndarray, size: tuple[int, int] = ERP_SIZE):
    """Integer-factor ERP + coverage-mask downsample (e.g. 2048x1024 -> 1024x512).

    RGB uses ``cv2.INTER_AREA``. A low-resolution pixel is covered only
    if every source pixel it averages is covered, so uncovered black never leaks into a
    covered pixel; true black pixels inside coverage stay valid.
    """
    erp = np.asarray(erp)
    mask = np.asarray(mask, dtype=bool)
    height, width = erp.shape[:2]
    out_w, out_h = (int(size[0]), int(size[1]))
    if mask.shape != (height, width):
        raise ValueError(f"Mask shape {mask.shape} does not match ERP {erp.shape[:2]}")
    if width % out_w or height % out_h or width // out_w != height // out_h:
        raise ValueError(f"Only integer, equal-factor downsampling is supported: {width}x{height} -> {size}")
    factor = width // out_w
    if factor == 1:
        return erp, mask
    small = cv2.resize(erp, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small_mask = mask.reshape(out_h, factor, out_w, factor).all(axis=(1, 3))
    return small, small_mask
