# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Render a point cloud as an equirectangular (ERP) video.

Each point is splatted into the 2x2 ERP pixels around its projection with bilinear x inverse-depth
weights. The right neighbour of the last column wraps to column 0. Invert camera-to-world poses
with ``poses.c2w_to_w2c`` and round to eight decimal places by default.
"""

from __future__ import annotations

import numpy as np
import torch

from .erp import ERP_SIZE
from .poses import render_w2c, validate_se3


def project_points_to_panorama(local_xyz: torch.Tensor) -> torch.Tensor:
    """Project camera-frame points to normalized ERP coordinates in [0, 1]."""
    x, y, z = local_xyz[:, 0], local_xyz[:, 1], local_xyz[:, 2]
    azimuth = torch.atan2(x, z)
    r = torch.norm(local_xyz, dim=1)
    elevation = torch.asin(torch.clamp(y / r, -1.0, 1.0))
    u = torch.clamp((azimuth + torch.pi) / (2 * torch.pi), 0.0, 1.0)
    v = torch.clamp((elevation + torch.pi / 2) / torch.pi, 0.0, 1.0)
    return torch.stack([u, v], dim=1)


def splatting_render_erp(xyz, pose_w2c, frame_size, color=None, device="cpu"):
    """Splat points into one ERP frame and return the uint8 RGB image and 0/255 coverage mask."""
    target_h, target_w = frame_size
    render_device = torch.device(device)
    xyz_torch = torch.as_tensor(xyz, dtype=torch.float32, device=render_device)
    pose_torch = torch.as_tensor(pose_w2c, dtype=torch.float32, device=render_device)
    ones = torch.ones((xyz_torch.shape[0], 1), dtype=xyz_torch.dtype, device=render_device)
    local_xyz = (pose_torch @ torch.cat([xyz_torch, ones], dim=1).T).T[:, :3]

    uv = project_points_to_panorama(local_xyz)
    uv[:, 0] *= target_w
    uv[:, 1] *= target_h
    depths = torch.norm(local_xyz, dim=1)
    valid = depths > 0.1
    if not valid.any():
        return (np.zeros((target_h, target_w, 3), dtype=np.uint8), np.zeros((target_h, target_w), dtype=np.uint8))
    uv = uv[valid]
    depths = depths[valid]
    if color is not None:
        point_colors = torch.as_tensor(color, dtype=torch.float32, device=render_device)[valid]
        if point_colors.max() > 1.0:
            point_colors = point_colors / 255.0
        point_colors = torch.clamp(point_colors, 0.0, 1.0)
    else:
        point_colors = torch.ones((uv.shape[0], 3), dtype=torch.float32, device=render_device)

    u, v = uv[:, 0], uv[:, 1]
    u_floor = torch.floor(u).long()
    v_floor = torch.floor(v).long()
    u_ceil = torch.remainder(u_floor + 1, target_w)  # longitude wraps: the last column splats into column 0
    v_ceil = torch.clamp(v_floor + 1, max=target_h - 1)
    wu = u - u_floor.float()
    wv = v - v_floor.float()
    depth_weights = 1.0 / (torch.abs(depths) + 1e-6)
    corners_w = ((1 - wu) * (1 - wv), wu * (1 - wv), (1 - wu) * wv, wu * wv)

    rendered = torch.zeros((3, target_h, target_w), dtype=torch.float32, device=render_device)
    weight_buffer = torch.zeros((target_h, target_w), dtype=torch.float32, device=render_device)
    flat_image = rendered.view(3, -1)
    flat_weight = weight_buffer.view(-1)

    def inside(rows, cols):
        return (rows >= 0) & (rows < target_h) & (cols >= 0) & (cols < target_w)

    corners = (
        (inside(v_floor, u_floor), v_floor * target_w + u_floor, corners_w[0] * depth_weights),
        (inside(v_floor, u_ceil), v_floor * target_w + u_ceil, corners_w[1] * depth_weights),
        (inside(v_ceil, u_floor), v_ceil * target_w + u_floor, corners_w[2] * depth_weights),
        (inside(v_ceil, u_ceil), v_ceil * target_w + u_ceil, corners_w[3] * depth_weights),
    )
    for valid_mask, indices, weights in corners:
        if valid_mask.any():
            idx_valid = indices[valid_mask]
            weight_valid = weights[valid_mask]
            color_valid = point_colors[valid_mask]
            flat_image.scatter_add_(1, idx_valid.unsqueeze(0).expand(3, -1), (color_valid * weight_valid.unsqueeze(1)).T)
            flat_weight.scatter_add_(0, idx_valid, weight_valid)

    rendered = flat_image.view(3, target_h, target_w)
    weight_buffer = flat_weight.view(target_h, target_w)
    valid_pixels = weight_buffer > 1e-6
    rendered[:, valid_pixels] = rendered[:, valid_pixels] / weight_buffer[valid_pixels].unsqueeze(0)
    rendered = rendered.permute(1, 2, 0)
    image = torch.clamp(rendered * 255, 0, 255).byte().cpu().numpy()
    mask = (valid_pixels * 255).byte().cpu().numpy()
    return image, mask


def render_erp_pcd_video(points, colors, c2w_list, size: tuple[int, int] = ERP_SIZE, device: str = "cpu",
                         pose_text_roundtrip: bool = True):
    """Render ``points`` ([M,3]) with ``colors`` ([M,3] in [0,1]) along world c2w poses ``[T,4,4]``.

    Returns (frames uint8 ``[T,H,W,3]``, masks uint8 ``[T,H,W]`` 0/255). ``size`` is (width, height).
    CPU (default) is deterministic; CUDA ``scatter_add_`` may change the float summation order.
    """
    c2w = validate_se3(np.asarray(c2w_list), None, "render poses")
    width, height = (int(size[0]), int(size[1]))
    xyz = torch.as_tensor(np.asarray(points), dtype=torch.float32, device=torch.device(device))
    rgb = torch.as_tensor(np.asarray(colors), dtype=torch.float32, device=torch.device(device))
    frames, masks = [], []
    for w2c in render_w2c(c2w, pose_text_roundtrip):
        frame, mask = splatting_render_erp(xyz, w2c, (height, width), rgb, device)
        frames.append(frame)
        masks.append(mask)
    return np.stack(frames), np.stack(masks)
