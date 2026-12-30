# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Shared-camera gauge alignment of a temporal Pi3 run to the frame-0 anchor run (data preparation).

Align the temporal reconstruction to the frame-0 anchors using the shared camera
when preparing video for training (Stage II data, ``pwp_prepare_data.py``): run A sees the frame-0 anchors,
run B the 93 frames of the centre camera, and both contain the same first image. Still-image
inference (``pwp_run.py``) never runs B and never calls this module.

Scale = median of ``z_A / z_B`` over pixels with frame-0 run confidence >= 0.3 and finite
positive depth in both runs; at least 500 such pixels are required. B's confidence is not used
because it can collapse while its depth remains usable. B's relative poses are scaled and attached
to A's first camera.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .poses import c2w_to_w2c, pose_text, validate_se3

CONF_THRES = 0.3
MIN_SHARED_PIXELS = 500
NUM_FRAMES = 93


def align_shared_camera(pred_a: dict, pred_b: dict, num_frames: int = NUM_FRAMES):
    """Return aligned B poses, scale, and count using frame-0 confidence and valid depths.

    B's confidence is not used because it can collapse while its depth remains usable.
    """
    z_a = pred_a["local_points"][0, ..., 2]
    z_b = pred_b["local_points"][0, ..., 2]
    if z_a.shape != z_b.shape:
        raise ValueError(f"Shared-image depth shapes differ: {z_a.shape} vs {z_b.shape}")
    conf_a = pred_a["conf"][0].reshape(z_a.shape)
    valid = ((conf_a >= CONF_THRES)
             & np.isfinite(z_a) & np.isfinite(z_b) & (z_a > 0) & (z_b > 0))
    count = int(valid.sum())
    if count < MIN_SHARED_PIXELS:
        raise ValueError(f"Alignment requires >= {MIN_SHARED_PIXELS} confident frame-0 pixels; found {count}")
    ratios = z_a[valid].astype(np.float64) / z_b[valid].astype(np.float64)
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid shared-depth scale: {scale}")
    relative = np.linalg.inv(pred_b["camera_poses"][0].astype(np.float64)) @ pred_b["camera_poses"]
    relative[:, :3, 3] *= scale
    aligned = pred_a["camera_poses"][0].astype(np.float64) @ relative
    validate_se3(aligned, num_frames, "aligned B poses")
    return aligned, scale, count


def write_w2c_pose_files(c2w: np.ndarray, directory) -> list:
    """Write one numbered world-to-camera pose file per frame and return the paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.txt"):
        old.unlink()
    paths = []
    for index, pose in enumerate(np.asarray(c2w)):
        path = directory / f"{index:03d}.txt"
        path.write_text(pose_text(c2w_to_w2c(pose)))
        paths.append(path)
    return paths
