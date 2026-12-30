# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Frame-0 rig composite and observation masks (camera seams, ego vehicle).

The composite is rotation-only: every ERP pixel takes one bilinear sample from the camera whose
optical axis is closest to the pixel direction. Masks are computed on the 2048x1024 ERP and
downsampled with ``erp.downsample_erp`` (a low-resolution pixel is kept only if all its source
pixels are kept).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rigs import RIG_ERP_SIZE, Rig, RigCamera

ELEVATION_LIMIT_DEG = 35.0
SEAM_SKIRT_PX = 4
_HOOD_GROW_ROWS = 4
_SUPPORT_MIN_Z = 0.05
_FAR_M = 1e6


def erp_directions(width: int, height: int) -> np.ndarray:
    """Unit ego directions of the ERP pixel centres; column ``width / 2`` is ego +x, left is +y."""
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    theta = np.pi - (u + 0.5) / width * 2 * np.pi
    phi = np.pi / 2 - (v + 0.5) / height * np.pi
    return np.stack([np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)], -1)


def elevation_band(width: int, height: int, max_deg: float = ELEVATION_LIMIT_DEG) -> np.ndarray:
    """Select ERP pixel centres strictly within the elevation band."""
    z = erp_directions(width, height)[..., 2]
    return np.abs(np.degrees(np.arcsin(np.clip(z, -1, 1)))) < max_deg


def _pixels(camera: RigCamera, p: np.ndarray):
    """Camera coordinates ``[N, 3]`` -> (px, py, z) in float64."""
    z = p[:, 2]
    K = camera.K
    if not camera.distortion:
        return K[0, 0] * p[:, 0] / np.maximum(z, 1e-6) + K[0, 2], K[1, 1] * p[:, 1] / np.maximum(z, 1e-6) + K[1, 2], z
    x = p[:, 0] / np.maximum(z, 1e-6)
    y = p[:, 1] / np.maximum(z, 1e-6)
    k1, k2, k3 = camera.distortion
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    return K[0, 0] * x * radial + K[0, 2], K[1, 1] * y * radial + K[1, 2], z


def _support(camera: RigCamera, directions: np.ndarray) -> np.ndarray:
    """Directions whose ray lands in the image with a one-pixel border."""
    px, py, z = _pixels(camera, directions @ camera.rotation)
    return ((z > _SUPPORT_MIN_Z) & (px >= 1.0) & (px < camera.width - 1.0)
            & (py >= 1.0) & (py < camera.height - 1.0))


def _far_projection(camera: RigCamera, directions: np.ndarray):
    """Project far points along ``directions`` [N, 3]; ``ok`` leaves room for a bilinear tap."""
    px, py, z = _pixels(camera, (_FAR_M * directions - camera.center[None, :]) @ camera.rotation)
    ok = (z > 0.5) & (px >= 1) & (px < camera.width - 2) & (py >= 1) & (py < camera.height - 2)
    return px, py, ok


def _bilinear(image: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    fx = (px - x0).astype(np.float32)[:, None]
    fy = (py - y0).astype(np.float32)[:, None]
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


@dataclass
class RigGeometry:
    directions: np.ndarray   # [H, W, 3]
    band: np.ndarray         # [H, W] bool, |elevation| < 35 deg
    support: list            # per camera [H, W] bool
    owner: np.ndarray        # [H, W] int16, camera index with the closest optical axis, -1 = none


def rig_geometry(rig: Rig, size: tuple[int, int] = RIG_ERP_SIZE) -> RigGeometry:
    width, height = size
    directions = erp_directions(width, height)
    flat = directions.reshape(-1, 3)
    band = np.abs(np.degrees(np.arcsin(np.clip(directions[..., 2], -1, 1)))) < ELEVATION_LIMIT_DEG
    support = []
    facing = np.full((height, width), -2.0, np.float32)
    owner = np.full((height, width), -1, np.int16)
    for index, camera in enumerate(rig.cameras):
        supported = _support(camera, flat).reshape(height, width)
        forward = (flat @ camera.rotation)[:, 2].reshape(height, width)
        closer = supported & (forward > facing)
        facing[closer] = forward[closer]
        owner[closer] = index
        support.append(supported)
    return RigGeometry(directions, band, support, owner)


def composite_rig_erp(images: dict, rig: Rig, geometry: RigGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Rig images (camera id -> RGB uint8) -> (ERP float32 [H, W, 3], written bool [H, W])."""
    height, width = geometry.band.shape
    domain = (geometry.owner >= 0) & geometry.band
    erp = np.zeros((height, width, 3), np.float32)
    written = np.zeros((height, width), bool)
    for index, camera in enumerate(rig.cameras):
        ys, xs = np.nonzero((geometry.owner == index) & domain)
        if not len(ys):
            continue
        px, py, ok = _far_projection(camera, geometry.directions[ys, xs])
        written[ys[ok], xs[ok]] = True
        erp[ys[ok], xs[ok]] = _bilinear(np.asarray(images[camera.id]).astype(np.float32), px[ok], py[ok])
    return erp, written


def adjacent_pairs(rig: Rig, geometry: RigGeometry) -> list[tuple[int, int]]:
    """Ring neighbours by optical-axis azimuth; the closing pair only if the two cameras overlap."""
    azimuth = [np.arctan2(c.rotation[1, 2], c.rotation[0, 2]) for c in rig.cameras]
    order = sorted(range(len(rig.cameras)), key=lambda i: azimuth[i])
    pairs = list(zip(order, order[1:]))
    if len(order) > 1 and (geometry.support[order[-1]] & geometry.support[order[0]]).any():
        pairs.append((order[-1], order[0]))
    return pairs


def seam_mask(rig: Rig, geometry: RigGeometry, skirt_px: int = SEAM_SKIRT_PX) -> np.ndarray:
    """Remove a full-band strip over each adjacent pair's overlap columns, widened by ``skirt_px``."""
    band = geometry.band
    height, width = band.shape
    rect = np.zeros((height, width), bool)
    rows = np.nonzero(band.any(1))[0]
    if len(rig.cameras) < 2 or not len(rows):
        return rect
    r0, r1 = int(rows.min()), int(rows.max())
    for a, b in adjacent_pairs(rig, geometry):
        occupied = (geometry.support[a] & geometry.support[b] & band).any(0)
        if not occupied.any():
            continue
        roll = width // 2 if (occupied[0] and occupied[-1]) else 0   # strip across the panorama edge
        columns = np.nonzero(np.roll(occupied, roll))[0]
        c0, c1 = int(columns.min()) - skirt_px, int(columns.max()) + skirt_px
        strip = np.zeros(width, bool)
        strip[max(c0, 0):min(c1 + 1, width)] = True
        rect[r0:r1 + 1, np.roll(strip, -roll)] = True
    return rect & band


def _boundary_hits(camera: RigCamera, px: np.ndarray, py: np.ndarray, extend: bool = False) -> np.ndarray:
    """Camera pixels at or below the ego-vehicle silhouette (a step curve sampled at ``scale``).

    ``extend`` carries the first and last silhouette values out to the image edges (no rig neighbour
    covers the image border of a single camera).
    """
    scale, rows = camera.ego_vehicle_boundary
    curve = np.asarray(rows, float)
    if extend:
        known = np.flatnonzero(~np.isnan(curve))
        curve = np.interp(np.arange(len(curve)), known, curve[known])
        px = np.clip(px, 0.0, camera.width - 1.0)
    cx = np.floor((px + 0.5) * scale - 0.5).astype(np.int64)
    cy = (py + 0.5) * scale - 0.5
    limit = curve[np.clip(cx, 0, len(curve) - 1)]
    good = (cx >= 0) & (cx < len(curve)) & ~np.isnan(limit)
    hit = np.zeros(cx.shape, bool)
    hit[good] = cy[good] >= limit[good]
    return hit


def ego_vehicle_mask(rig: Rig, geometry: RigGeometry, extend: bool = False) -> np.ndarray:
    """Remove ERP pixels whose owning camera sees the ego vehicle, grown up and filled to the band bottom."""
    band = geometry.band
    height, width = band.shape
    body = np.zeros((height, width), bool)
    for index, camera in enumerate(rig.cameras):
        if camera.ego_vehicle_boundary is None:
            continue
        ys, xs = np.nonzero(band & (geometry.owner == index))
        if not len(ys):
            continue
        px, py, ok = _far_projection(camera, geometry.directions[ys, xs])
        if not ok.any():
            continue
        hit = _boundary_hits(camera, px[ok], py[ok], extend)
        selected = np.nonzero(ok)[0][hit]
        body[ys[selected], xs[selected]] = True
    grown = body.copy()
    for offset in range(1, _HOOD_GROW_ROWS + 1):
        grown[:-offset] |= body[offset:]
    body = grown
    has_band = band.any(0)
    band_bottom = np.where(has_band, height - 1 - np.argmax(band[::-1], axis=0), -1)
    for x in np.nonzero(body.any(0))[0]:
        top = int(np.argmax(body[:, x]))
        body[top:band_bottom[x] + 1, x] = True
    return body & band


def camera_ego_vehicle_mask(camera: RigCamera) -> np.ndarray:
    """Select image pixels at or below the camera's ego-vehicle silhouette."""
    if camera.ego_vehicle_boundary is None:
        return np.zeros((camera.height, camera.width), dtype=bool)
    v, u = np.meshgrid(np.arange(camera.height, dtype=float), np.arange(camera.width, dtype=float), indexing="ij")
    return _boundary_hits(camera, u.ravel(), v.ravel()).reshape(camera.height, camera.width)


def rig_remove_mask(rig: Rig | None, size: tuple[int, int] = RIG_ERP_SIZE, *, enabled: bool = True,
                    geometry: RigGeometry | None = None, seams: bool = True,
                    extend_boundary: bool = False) -> tuple[np.ndarray, dict[str, float]]:
    """Return outside-band | seam | ego vehicle and each rule's share of the ERP."""
    if not enabled:
        return np.zeros(size[::-1], dtype=bool), dict(seam=0.0, elevation=0.0, ego_vehicle=0.0)
    if rig is None:
        band = elevation_band(*size)
        seam = body = np.zeros_like(band)
    else:
        geometry = geometry if geometry is not None else rig_geometry(rig, size)
        band = geometry.band
        seam = seam_mask(rig, geometry) if seams else np.zeros_like(band)
        body = ego_vehicle_mask(rig, geometry, extend_boundary)
    return ~band | seam | body, {
        "seam": float(seam.mean()), "elevation": float((~band).mean()), "ego_vehicle": float(body.mean()),
    }


def observe_rig(images: dict, rig: Rig, size: tuple[int, int] = RIG_ERP_SIZE, *,
                enabled: bool = True) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Frame-0 rig observation at ``size``: (ERP uint8 black where removed, keep bool, removed shares)."""
    geometry = rig_geometry(rig, size)
    erp, written = composite_rig_erp(images, rig, geometry)
    remove, shares = rig_remove_mask(rig, size, enabled=enabled, geometry=geometry)
    keep = written & ~remove
    erp[~keep] = 0
    return np.clip(erp, 0, 255).astype(np.uint8), keep, shares


__all__ = ["ELEVATION_LIMIT_DEG", "SEAM_SKIRT_PX", "RigGeometry", "adjacent_pairs", "camera_ego_vehicle_mask",
           "composite_rig_erp", "ego_vehicle_mask", "elevation_band", "erp_directions", "observe_rig",
           "rig_geometry", "rig_remove_mask", "seam_mask"]
