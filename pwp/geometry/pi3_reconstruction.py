# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Reconstruct a still observation in Pi3 world coordinates.

Input: ``[N, 3, H, W]`` float32 in [0, 1] with N = 1 (single perspective view) or N = 8 (the eight
frame-0 anchors of an ERP or a rig). One Pi3 forward, never the temporal "B" pass: a still has no
later frames, so trajectories come from presets or ``--poses`` (``trajectories.py``).

``camera0_c2w`` is Pi3's pose of view 0 (the observation or the forward anchor).
Render poses are ``camera0_c2w @ relative_c2w``. ``points_camera0()`` transforms the
cloud into camera-0 coordinates.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import torch

from .poses import validate_se3

PI3_REPO_ID = "yyfz233/Pi3"
PI3_REVISION = "ae722e7039287d0c8fde9f11f197f804f44b510c"
CONF_THRES = 0.3               # minimum point confidence
EDGE_RTOL = 0.03               # relative depth edge tolerance
ALLOWED_VIEW_COUNTS = (1, 8)


@dataclass(frozen=True)
class StillReconstruction:
    points: np.ndarray            # [M, 3] float32, Pi3 world frame, view-major row-major order
    colors: np.ndarray            # [M, 3] float32 in [0, 1] (quantized to uint8 before scaling)
    camera_poses: np.ndarray      # [N, 4, 4] float32 Pi3 c2w of every input view
    camera0_c2w: np.ndarray       # [4, 4] float64 c2w of view 0
    local_points: np.ndarray      # [N, H, W, 3] float32 camera-frame points
    conf: np.ndarray              # [N, H, W] float32 sigmoid confidence, depth edges set to 0
    cloud_mask: np.ndarray        # [N, H, W] bool, pixels that became cloud points
    num_views: int

    def points_camera0(self) -> np.ndarray:
        """The cloud in the camera-0 frame (float64)."""
        w2c = np.linalg.inv(self.camera0_c2w)
        return self.points.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]

    def median_depth(self) -> float:
        """Robust scene scale: median z of view 0's cloud pixels (its own camera frame)."""
        depth = self.local_points[0, ..., 2][self.cloud_mask[0]].astype(np.float64)
        depth = depth[np.isfinite(depth) & (depth > 0)]
        if depth.size == 0:
            raise ValueError("View 0 has no confident positive depth; cannot set a trajectory scale")
        return float(np.median(depth))


def load_pi3(device: str = "cuda", revision: str = PI3_REVISION, local_files_only: bool = False):
    """Load Pi3 from the installed ``pi3`` package; weights are fetched from HF only when called."""
    from pi3.models.pi3 import Pi3

    model = Pi3.from_pretrained(PI3_REPO_ID, revision=revision, local_files_only=local_files_only)
    return model.eval().to(device)


def _check_input(images: torch.Tensor) -> torch.Tensor:
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Pi3 input must be a [N, 3, H, W] tensor, got {getattr(images, 'shape', type(images))}")
    if images.shape[0] not in ALLOWED_VIEW_COUNTS:
        raise ValueError(f"A-only reconstruction takes N in {ALLOWED_VIEW_COUNTS} views, got N={images.shape[0]}")
    if images.shape[2] % 14 or images.shape[3] % 14:
        raise ValueError(f"Pi3 input H and W must be multiples of 14, got {tuple(images.shape[2:])}")
    if images.dtype != torch.float32:
        raise ValueError(f"Pi3 input must be float32 in [0, 1], got {images.dtype}")
    return images


def _forward_precision(device: torch.device):
    """Autocast for the Pi3 forward: bfloat16 on CUDA GPUs of compute capability 8 or newer, float16 on older
    CUDA GPUs, none (float32) on the CPU."""
    if device.type != "cuda":
        return contextlib.nullcontext()
    major, _minor = torch.cuda.get_device_capability(device)
    return torch.amp.autocast("cuda", dtype=torch.bfloat16 if major >= 8 else torch.float16)


def pi3_predictions(model, images: torch.Tensor, device=None) -> dict:
    """One Pi3 forward on ``[N,3,H,W]`` (any N, no input check) -> float32 numpy arrays without the batch axis.

    Keys: ``points``, ``local_points``, ``camera_poses`` (the model outputs), ``conf`` (sigmoid of the model's
    confidence logits, set to 0 on depth edges: ``pi3.utils.geometry.depth_edge`` of the camera-frame depth with
    relative tolerance ``EDGE_RTOL``) and ``images`` (the input as ``[N,H,W,3]``).
    """
    from pi3.utils.geometry import depth_edge

    device = torch.device(device) if device is not None else next(model.parameters()).device
    batch = images.to(device)[None]
    with torch.no_grad():
        with _forward_precision(device):
            outputs = model(batch)
        confidence = torch.sigmoid(outputs["conf"])
        confidence[depth_edge(outputs["local_points"][..., 2], rtol=EDGE_RTOL)] = 0.0
        selected = {"points": outputs["points"], "local_points": outputs["local_points"], "conf": confidence,
                    "camera_poses": outputs["camera_poses"], "images": batch.permute(0, 1, 3, 4, 2)}
    return {key: value.detach().float().cpu().numpy()[0] for key, value in selected.items()}


def run_pi3_forward(model, images: torch.Tensor, device=None) -> dict:
    """One Pi3 forward on ``[N,3,H,W]`` (N = 1 or 8); numpy predictions without the batch dimension."""
    return pi3_predictions(model, _check_input(images), device=device)


def filter_cloud(predictions: dict, conf_thres: float = CONF_THRES, valid_masks: np.ndarray | None = None):
    """Confident points and colours of all input views; returns (points, colors, cloud_mask).

    Keep a pixel when ``conf >= conf_thres`` and
    ``conf > 1e-5``, over every input view, in view-major row-major order; colours are quantised to
    uint8 (``uint8(image * 255)``) and returned as ``/ 255`` floats.
    ``valid_masks`` (bool ``[N,H,W]``) additionally drops pixels outside the observed coverage (rig
    inputs). With ``None``, apply no additional coverage mask.
    """
    points = predictions["points"]
    grid = points.shape[:-1]
    confidence = predictions["conf"].reshape(grid)
    keep = (confidence >= conf_thres) & (confidence > 1e-5)
    if valid_masks is not None:
        valid_masks = np.asarray(valid_masks, dtype=bool)
        if valid_masks.shape != grid:
            raise ValueError(f"valid_masks shape {valid_masks.shape} must be {grid}")
        keep &= valid_masks
    selected = points[keep]
    if not keep.any() or not np.isfinite(selected).all():
        raise ValueError("Pi3 produced no confident cloud points, or confident points are not finite")
    rgb = predictions["images"]
    if rgb.ndim == 4 and rgb.shape[1] == 3:          # [N,3,H,W] -> [N,H,W,3]
        rgb = np.moveaxis(rgb, 1, -1)
    quantised = (rgb.reshape(-1, 3)[keep.reshape(-1)] * 255).astype(np.uint8)
    return np.ascontiguousarray(selected, dtype=np.float32), quantised.astype(np.float32) / 255.0, keep


def reconstruct_still(model, images: torch.Tensor, valid_masks: np.ndarray | None = None,
                      conf_thres: float = CONF_THRES, device=None, forward=None) -> StillReconstruction:
    """A-only reconstruction: exactly one Pi3 forward on 1 or 8 views of the same instant."""
    predictions = (forward(model, images) if forward is not None else run_pi3_forward(model, images, device=device))
    points, colors, cloud_mask = filter_cloud(predictions, conf_thres, valid_masks)
    poses = predictions["camera_poses"]
    validate_se3(poses, images.shape[0], "Pi3 A poses")
    return StillReconstruction(points, colors, poses, poses[0].astype(np.float64),
                               predictions["local_points"], predictions["conf"].reshape(poses.shape[0], *images.shape[2:]),
                               cloud_mask, int(images.shape[0]))
