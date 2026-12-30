# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.

"""No-video-path partial-hardlock pipeline with the PwP sampler."""

import contextlib
import sys

import torch

from cosmos_transfer2._src.imaginaire.utils import log
from cosmos_transfer2._src.transfer2.inference.inference_pipeline_partial_hardlock_no_video_path import (
    ControlVideo2WorldInferencePartialHardlockNoVideoPath,
)
from cosmos_transfer2._src.transfer2.pwp_geometry.frame_size import (
    NATIVE_RESOLUTION,
    check_native_erp_input,
    resolution_for_frame_size,
)
from cosmos_transfer2._src.transfer2.pwp_geometry.inference_techniques import (
    PWP_SAMPLER,
    mask_control,
)
from cosmos_transfer2._src.transfer2.pwp_geometry.masks import erode_guided_generation_mask_circular_width
from cosmos_transfer2._src.transfer2.pwp_geometry.method import NATIVE_FRAME_SIZE, check_choice


class PwPGeometryInferencePartialHardlockNoVideoPath(ControlVideo2WorldInferencePartialHardlockNoVideoPath):
    """Adds the PwP switches to the experiment overrides, checks them against the checkpoint stamp after loading,
    reads the inputs at the PwP frame size, and erodes the hardlock mask with wrap-around when the VAE padding is
    circular. The PwP sampler uses latent rotation with a border-weighted two-view rotation ensemble.
    Off unless enabled: masking the PCD control with the
    hardlock mask as in Stage 1 training."""

    def __init__(
        self,
        *args,
        pwp_vae_w_padding: str,
        pwp_sphere_pos_emb: str,
        pwp_frame_size: str = NATIVE_FRAME_SIZE,
        pwp_mask_pcd: bool = False,
        exp_override_opts=None,
        **kwargs,
    ):
        self.pwp_vae_w_padding = check_choice("vae_w_padding", pwp_vae_w_padding)
        self.pwp_sphere_pos_emb = check_choice("sphere_pos_emb", pwp_sphere_pos_emb)
        self.pwp_frame_size = check_choice("frame_size", pwp_frame_size)
        self.pwp_resolution = resolution_for_frame_size(pwp_frame_size)
        exp_override_opts = list(exp_override_opts or []) + [
            f"model.config.pwp_vae_w_padding={pwp_vae_w_padding}",
            f"model.config.pwp_sphere_pos_emb={pwp_sphere_pos_emb}",
        ]
        super().__init__(*args, exp_override_opts=exp_override_opts, **kwargs)
        self.pwp_checkpoint_method = self.model.pwp_check_checkpoint()
        self.pwp_mask_pcd = pwp_mask_pcd
        self.model.pwp_latent_rotation = PWP_SAMPLER["latent_rotation"]
        self.model.pwp_rotation_ensemble = PWP_SAMPLER["rotation_ensemble"]
        self.model.pwp_ensemble_weighting = PWP_SAMPLER["ensemble_weighting"]

    def pwp_sampler(self) -> dict:
        return {
            "latent_rotation": self.model.pwp_latent_rotation,
            "rotation_ensemble": self.model.pwp_rotation_ensemble,
            "ensemble_weighting": self.model.pwp_ensemble_weighting,
        }

    def generate_img2world_no_video_path(self, *args, resolution: str = "720", pwp_pcd_mask: str | None = None, **kwargs):
        """The frame size replaces the per-sample ``resolution`` (the JSON's "720" is ignored)."""
        log.info(f"PwP: frame size {self.pwp_frame_size} (resolution key {self.pwp_resolution})")
        log.info(f"PwP sampler: {self.pwp_sampler()}, mask_pcd={self.pwp_mask_pcd}")
        with contextlib.ExitStack() as stack:
            if self.pwp_mask_pcd:
                mask_path = pwp_pcd_mask if pwp_pcd_mask is not None else kwargs.get("guided_generation_mask")
                stack.enter_context(
                    self._masked_control_reader(mask_path, kwargs.get("max_frames"))
                )
            return super().generate_img2world_no_video_path(*args, resolution=self.pwp_resolution, **kwargs)

    @contextlib.contextmanager
    def _masked_control_reader(self, mask_path, max_frames):
        """Mask each control frame outside the frame-0 observation within this context."""
        if mask_path is None:
            raise ValueError("pwp_mask_pcd needs pwp_pcd_mask or guided_generation_mask")
        module = sys.modules[ControlVideo2WorldInferencePartialHardlockNoVideoPath.__module__]
        original = module.read_and_process_control_input

        def read_masked(*args, **kwargs):
            control_input_dict, mask_video_dict = original(*args, **kwargs)
            for key, control in control_input_dict.items():
                mask = self._read_guided_generation_mask(
                    mask_path,
                    h=control.shape[-2],
                    w=control.shape[-1],
                    resolution=kwargs.get("resolution", self.pwp_resolution),
                    max_frames=max_frames,
                )
                control_input_dict[key] = mask_control(control, mask)
                log.info(f"PwP: {key} is black outside the frame-0 observation mask in every frame (as in training)")
            return control_input_dict, mask_video_dict

        module.read_and_process_control_input = read_masked
        try:
            yield
        finally:
            module.read_and_process_control_input = original

    def _build_surrogate_input_video(self, *args, **kwargs):
        outputs = super()._build_surrogate_input_video(*args, **kwargs)
        if kwargs.get("resolution") == NATIVE_RESOLUTION:
            original_h, original_w = outputs[-1]
            check_native_erp_input(original_h, original_w, source="The control video")
        return outputs

    def _erode_guided_generation_mask(self, mask_C_T_H_W: torch.Tensor, erode_px: int) -> torch.Tensor:
        if self.pwp_vae_w_padding == "circular":
            if erode_px > 0:
                log.info(f"PwP: eroding the hardlock mask by {erode_px}px with horizontal wrap-around")
            return erode_guided_generation_mask_circular_width(mask_C_T_H_W, erode_px)
        return ControlVideo2WorldInferencePartialHardlockNoVideoPath._erode_guided_generation_mask(
            mask_C_T_H_W, erode_px
        )


__all__ = ["PwPGeometryInferencePartialHardlockNoVideoPath"]
