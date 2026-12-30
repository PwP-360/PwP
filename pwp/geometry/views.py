# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""The eight frame-0 Pi3 anchor views (616x406, HFOV 90 deg, pitch 0) cut from an ERP.

Rig anchors advance by +45 degrees of ego yaw, toward ego left. User ERP anchors
advance by -45 degrees. Both start at the forward view.

View 0 (the forward view, Pi3's reference camera) is the same in both orders; the orders are
mirror images for views 1..7. A single perspective observation never goes through this module:
it is sent to Pi3 on its own (``single_view.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .erp import erp_to_perspective, perspective_focal, view_rotation

VIEW_SIZE = (616, 406)  # anchor width and height in pixels
VIEW_HFOV_DEG = 90.0
V4_YAWS_DEG = tuple(45.0 * j for j in range(8))
LEGACY_ERP_YAWS_DEG = tuple(-45.0 * j for j in range(8))
ORDERS = {"v4": V4_YAWS_DEG, "erp_legacy": LEGACY_ERP_YAWS_DEG}


def view_intrinsics(size: tuple[int, int] = VIEW_SIZE, hfov_deg: float = VIEW_HFOV_DEG) -> np.ndarray:
    """K of the sampled views (OpenCV convention, integer coordinates = pixel centres).

    The sampler casts pixel i along x = (i + 0.5 - W/2) / f with square pixels, so
    fx = fy = (W/2) / tan(HFOV/2) = 308 and (cx, cy) = (W/2 - 0.5, H/2 - 0.5) = (307.5, 202.5).
    """
    width, height = size
    focal = float(perspective_focal(width, hfov_deg))
    return np.array([[focal, 0.0, width / 2 - 0.5], [0.0, focal, height / 2 - 0.5], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class ViewSet:
    images: np.ndarray        # [N, H, W, 3] uint8
    masks: np.ndarray         # [N, H, W] bool, True = observed (nearest-sampled coverage)
    K: np.ndarray             # [3, 3] shared intrinsics
    rotations: np.ndarray     # [N, 3, 3] R_cam0_from_view (right-down-forward)
    yaws_deg: tuple           # ego yaw per view, positive toward ego left
    order: str

    def pi3_input(self) -> torch.Tensor:
        return images_to_pi3_tensor(self.images)


def cut_views(erp: np.ndarray, yaws_deg, mask: np.ndarray | None = None, order: str = "custom",
              size: tuple[int, int] = VIEW_SIZE, hfov_deg: float = VIEW_HFOV_DEG) -> ViewSet:
    """Cut level views at ``yaws_deg`` (ego yaw) from ``erp``; ``mask`` (bool [H,W]) uses nearest."""
    erp = np.asarray(erp)
    if erp.dtype != np.uint8 or erp.ndim != 3 or erp.shape[2] != 3:
        raise ValueError(f"Expected RGB uint8 ERP [H, W, 3], got {erp.dtype} {erp.shape}")
    if mask is None:
        mask = np.ones(erp.shape[:2], dtype=bool)
    mask = np.asarray(mask)
    if mask.shape != erp.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match ERP {erp.shape[:2]}")
    mask_u8 = (mask.astype(bool) * np.uint8(255)).astype(np.uint8)
    images, masks = [], []
    for yaw in yaws_deg:
        images.append(erp_to_perspective(erp, yaw, 0.0, hfov_deg, size, "bilinear"))
        masks.append(erp_to_perspective(mask_u8, yaw, 0.0, hfov_deg, size, "nearest") > 127)
    return ViewSet(np.stack(images), np.stack(masks), view_intrinsics(size, hfov_deg),
                   np.stack([view_rotation(yaw) for yaw in yaws_deg]), tuple(float(y) for y in yaws_deg), order)


def views_for_erp_input(erp: np.ndarray) -> ViewSet:
    """Cut eight anchors from a 1024x512 ERP in decreasing ego yaw."""
    return cut_views(erp, LEGACY_ERP_YAWS_DEG, None, "erp_legacy")


def views_for_rig_erp(erp: np.ndarray, mask: np.ndarray) -> ViewSet:
    """Cut eight anchors and coverage masks from a rig ERP in increasing ego yaw."""
    return cut_views(erp, V4_YAWS_DEG, mask, "v4")


def images_to_pi3_tensor(images: np.ndarray) -> torch.Tensor:
    """Convert uint8 images ``[N,H,W,3]`` to float32 tensors ``[N,3,H,W]`` in [0, 1]."""
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Expected uint8 [N, H, W, 3] images, got {images.dtype} {images.shape}")
    return torch.from_numpy(np.array(images, dtype=np.uint8, copy=True)).permute(0, 3, 1, 2).contiguous().float().div(255)
