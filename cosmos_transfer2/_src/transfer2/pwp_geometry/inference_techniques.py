# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.

"""ERP inference techniques of the PwP hardlock pipeline.

The PwP sampler uses latent rotation during denoising with a two-view rotation ensemble weighted by the
  distance from each view's border. Every network call sees the latent and everything aligned with it rolled
  horizontally by a multiple of the patch width; the velocity is rolled back before the sampler step. The sampler
  state therefore always stays in the original orientation (the UniPC sampler keeps earlier outputs), and the only
  change is where the left/right array border, i.e. the 360° seam, falls for the network. Each step draws a seeded
  random base roll; the two views are that roll and the roll half a width further, combined with sine-squared
  border-distance weights. The observation replaces the hardlocked frame-0 region.

PCD masking sets the control video to black outside the visible region of frame 0 in every frame.
Use the full hardlock mask.
"""

from __future__ import annotations

import math
from dataclasses import fields

import numpy as np
import torch
from torch import Tensor

# Use separate random streams for latent rotation and sampling noise.
_ROTATION_STREAM = 2

# Each step draws a seeded latent roll and blends two views half a width apart with sine-squared border weights.
PWP_SAMPLER = {"latent_rotation": True, "rotation_ensemble": 2, "ensemble_weighting": "border"}


# Condition fields that are not laid out on the latent or pixel grid (text and image-context tokens, scalars).
NON_SPATIAL_CONDITION_FIELDS = frozenset(
    {"crossattn_emb", "img_context_emb", "fps", "num_conditional_frames_B"}
)


def ensemble_shifts(latent_width: int, patch: int, count: int, shift: int) -> list[int]:
    """Evenly spaced circular rolls, rounded to the network's patch width."""
    if patch < 1 or latent_width < 1 or latent_width % patch or count < 1 or shift % patch:
        raise ValueError("Rotation ensemble needs positive width/patch/count and patch-aligned width and shift")
    return [(shift + round(k * latent_width / count / patch) * patch) % latent_width for k in range(count)]


def ensemble_border_weights(latent_width: int, shifts: list[int]) -> Tensor:
    """Normalized sine-squared border distances in original-column coordinates, as CPU float32 [K, W]."""
    if not isinstance(latent_width, int) or latent_width < 1 or not shifts:
        raise ValueError("Border weights need a positive integer width and nonempty shifts")
    if any(not isinstance(shift, int) for shift in shifts):
        raise ValueError("Border weights need integer shifts")
    columns = torch.arange(latent_width, dtype=torch.float64)
    rolled = (columns[None, :] + torch.tensor(shifts, dtype=torch.float64)[:, None]) % latent_width
    distance = torch.minimum(rolled + 0.5, latent_width - 0.5 - rolled)
    weights = torch.sin(math.pi * distance / latent_width).square()
    return (weights / weights.sum(dim=0, keepdim=True)).float()


class RotationSchedule:
    """Seeded random roll per network call, a multiple of the patch width in ``[0, latent width)``."""

    def __init__(self, seed: int, patch: int) -> None:
        self.patch = patch
        self.rng = np.random.default_rng([seed, _ROTATION_STREAM])
        self.shifts: list[int] = []

    def next(self, latent_width: int) -> int:
        if latent_width % self.patch:
            raise ValueError(f"Latent width {latent_width} is not a multiple of the patch width {self.patch}")
        shift = int(self.rng.integers(latent_width // self.patch)) * self.patch
        self.shifts.append(shift)
        return shift


def roll_width(x: Tensor, shift: int) -> Tensor:
    return x if shift == 0 else torch.roll(x, shifts=shift, dims=-1)


def _map_grid_fields(condition, amount: int, latent_hw: tuple[int, int], patch: int, op, action: str):
    """The condition with ``op(field, columns, dim)`` applied to every field on the latent or pixel grid.

    ``amount`` is in latent columns. A tensor field whose last two dims are ``k`` times the latent ``(H, W)``
    (``k = 1``: latent, ``k = 8``: pixels) gets ``k * amount`` columns along its last dim; a spatio-temporal control
    weight ``[M, B, T, H/patch, W/patch, 1]`` gets ``amount / patch`` along dim -2. Any other tensor field must be
    listed in ``NON_SPATIAL_CONDITION_FIELDS``; an unknown one raises, so no grid-aligned input is silently skipped.
    """
    height, width = latent_hw
    if amount % patch:
        raise ValueError(f"{action.capitalize()} by {amount} is not a multiple of the patch width {patch}")
    kwargs = {field.name: getattr(condition, field.name) for field in fields(condition)}
    for name, value in kwargs.items():
        if not isinstance(value, Tensor) or value.ndim < 2:
            continue
        if name == "control_context_scale" and value.ndim == 6:
            if tuple(value.shape[-3:-1]) != (height // patch, width // patch):
                raise ValueError(f"Control weight map {tuple(value.shape)} does not match the latent {latent_hw}")
            kwargs[name] = op(value, amount // patch, -2)
            continue
        scale = value.shape[-1] // width
        if scale >= 1 and tuple(value.shape[-2:]) == (scale * height, scale * width):
            kwargs[name] = op(value, scale * amount, -1)
        elif name not in NON_SPATIAL_CONDITION_FIELDS:
            raise ValueError(f"Cannot {action} condition field {name!r} with shape {tuple(value.shape)}")
    return type(condition)(**kwargs)


def roll_condition(condition, shift: int, latent_hw: tuple[int, int], patch: int):
    """The condition with every field on the latent or pixel grid rolled with the latent by ``shift`` columns."""
    return _map_grid_fields(
        condition, shift, latent_hw, patch, lambda x, n, dim: torch.roll(x, shifts=n, dims=dim), "roll"
    )


def mask_control(control_C_T_H_W: Tensor, mask: Tensor) -> Tensor:
    """``control`` (range [0, 255]) black outside frame 0 of ``mask`` (range [0, 1], ``[..., H, W]``) in every frame."""
    keep_H_W = mask.reshape(-1, *mask.shape[-2:])[0] >= 0.5  # first channel, frame 0
    if tuple(keep_H_W.shape) != tuple(control_C_T_H_W.shape[-2:]):
        raise ValueError(f"Mask {tuple(keep_H_W.shape)} and control {tuple(control_C_T_H_W.shape)} differ in size")
    return control_C_T_H_W * keep_H_W.to(device=control_C_T_H_W.device, dtype=control_C_T_H_W.dtype)


def rotated_denoise(denoise_fn, shift: int, patch: int, noise: Tensor, xt: Tensor, timesteps: Tensor, condition):
    """``denoise_fn`` on the inputs rolled by ``shift`` latent columns; the prediction is rolled back."""
    if shift == 0:
        return denoise_fn(noise, xt, timesteps, condition)
    condition = roll_condition(condition, shift, tuple(xt.shape[-2:]), patch)
    prediction = denoise_fn(roll_width(noise, shift), roll_width(xt, shift), timesteps, condition)
    return roll_width(prediction, -shift)


__all__ = [
    "NON_SPATIAL_CONDITION_FIELDS",
    "PWP_SAMPLER",
    "RotationSchedule",
    "ensemble_border_weights",
    "ensemble_shifts",
    "mask_control",
    "roll_condition",
    "roll_width",
    "rotated_denoise",
]
