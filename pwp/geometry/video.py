# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Split Pi3 for a VIDEO clip (Stage II data preparation only): A pass, B pass, alignment, PCD render.

Reconstruct the cloud and temporal poses from in-memory images:

* A: one Pi3 forward on the eight frame-0 anchors in increasing ego yaw; only A's
  confident points become the cloud (``pi3_reconstruction.filter_cloud``; points outside the observed
  coverage are dropped with ``valid_masks``).
* B: one Pi3 forward on the 93 centre (yaw 0) views, the first of which is the *identical* image
  that A saw as view 0 (checked byte for byte).
* B's trajectory is attached to A's gauge with ``alignment.align_shared_camera`` (median shared-depth
  ratio, frame-0 run confidence >= 0.3 and finite positive depths in both runs, >= 500 pixels).
* A's cloud is rendered along the aligned B poses (``renderer.render_erp_pcd_video``, 8-decimal
  pose-text round trip). The PCD is never multiplied by any mask.

Still-image inference never imports this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .alignment import align_shared_camera
from .erp import ERP_SIZE
from .pi3_reconstruction import CONF_THRES, filter_cloud, pi3_predictions
from .poses import validate_se3
from .renderer import render_erp_pcd_video

NUM_ANCHORS = 8


@dataclass(frozen=True)
class SplitResult:
    frames: np.ndarray          # [T, H, W, 3] uint8 PCD video (unmasked)
    render_masks: np.ndarray    # [T, H, W] uint8 0/255 pixels hit by a point
    c2w: np.ndarray             # [T, 4, 4] float64 aligned B poses in A's world frame
    scale: float
    valid_pixels: int
    num_points: int


def pi3_forward(model, images: torch.Tensor, device=None) -> dict:
    """One Pi3 forward on ``[N,3,H,W]`` float32 in [0,1] for any N (B pass needs N = 93).

    Same pre/post-processing as ``pi3_reconstruction.run_pi3_forward`` (``pi3_reconstruction.pi3_predictions``):
    bf16 (capability >= 8) or fp16 autocast on CUDA, sigmoid confidence, depth edges (rtol 0.03) set to 0.
    """
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Pi3 input must be a [N, 3, H, W] tensor, got {getattr(images, 'shape', type(images))}")
    if images.shape[2] % 14 or images.shape[3] % 14 or images.dtype != torch.float32:
        raise ValueError(f"Pi3 input must be float32 with H, W multiples of 14, got {images.dtype} {tuple(images.shape)}")
    return pi3_predictions(model, images, device=device)


def split_pcd_video(model, anchors: torch.Tensor, centre: torch.Tensor, anchor_masks: np.ndarray | None,
                    size: tuple[int, int] = ERP_SIZE, render_device: str = "cpu", forward=pi3_forward,
                    align=align_shared_camera) -> SplitResult:
    """A (8 anchors) -> cloud; B (centre views, ``centre[0]`` == ``anchors[0]``) -> aligned poses -> PCD video.

    ``anchor_masks`` (bool ``[8,H,W]``, True = observed) restricts the cloud to observed pixels.
    ``forward`` / ``align`` are injectable for tests.
    """
    if anchors.ndim != 4 or anchors.shape[0] != NUM_ANCHORS:
        raise ValueError(f"A pass takes the {NUM_ANCHORS} frame-0 anchors, got {tuple(anchors.shape)}")
    if centre.ndim != 4 or centre.shape[0] < 2 or centre.shape[1:] != anchors.shape[1:]:
        raise ValueError(f"B pass takes T >= 2 centre views shaped like the anchors, got {tuple(centre.shape)}")
    if not torch.equal(centre[0], anchors[0]):
        raise ValueError("B's first image must be the identical frame-0 centre image that A saw as view 0")
    num_frames = int(centre.shape[0])

    pred_a = forward(model, anchors)
    validate_se3(pred_a["camera_poses"], NUM_ANCHORS, "Pi3 A poses")
    points, colors, _ = filter_cloud(pred_a, CONF_THRES, anchor_masks)
    shared_a = {key: np.asarray(pred_a[key])[:1].copy() for key in ("local_points", "conf", "camera_poses")}
    del pred_a

    pred_b = forward(model, centre)
    validate_se3(pred_b["camera_poses"], num_frames, "Pi3 B poses")
    aligned, scale, valid_pixels = align(shared_a, pred_b, num_frames=num_frames)
    del pred_b

    frames, render_masks = render_erp_pcd_video(points, colors, aligned, size=size, device=render_device)
    return SplitResult(frames, render_masks, np.asarray(aligned, dtype=np.float64), float(scale),
                       int(valid_pixels), int(points.shape[0]))


__all__ = ["NUM_ANCHORS", "SplitResult", "pi3_forward", "split_pcd_video"]
