# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.

"""Partial-hardlock inference model with the PwP DiT, optional circular VAE width padding and the PwP sampler."""

from typing import Dict, Optional

import attrs
import torch

from cosmos_transfer2._src.imaginaire.utils import log
from cosmos_transfer2._src.transfer2.models.vid2vid_model_control_vace_rectified_flow_partial_hardlock import (
    ControlVideo2WorldModelRectifiedFlowPartialHardlock,
    ControlVideo2WorldRectifiedFlowPartialHardlockConfig,
)
from cosmos_transfer2._src.transfer2.pwp_geometry.inference_techniques import (
    RotationSchedule,
    ensemble_border_weights,
    ensemble_shifts,
    rotated_denoise,
)
from cosmos_transfer2._src.transfer2.pwp_geometry.method import UNSET, check_choice
from cosmos_transfer2._src.transfer2.pwp_geometry.model import PwPGeometryModelMixin


@attrs.define(slots=False)
class PwPGeometryPartialHardlockConfig(ControlVideo2WorldRectifiedFlowPartialHardlockConfig):
    """The two switches that change the network or the VAE; the area loss only affects training."""

    pwp_vae_w_padding: str = UNSET
    pwp_sphere_pos_emb: str = UNSET
    pwp_sphere_pos_emb_hidden_dim: int = 256


class PwPGeometryPartialHardlockModel(PwPGeometryModelMixin, ControlVideo2WorldModelRectifiedFlowPartialHardlock):
    config: PwPGeometryPartialHardlockConfig

    # Sampler settings applied by the PwP inference pipeline.
    pwp_latent_rotation: bool = False
    pwp_rotation_ensemble: int = 1
    pwp_ensemble_weighting: str = "uniform"
    _pwp_rotation: Optional[RotationSchedule] = None
    _pwp_latent_roll: int = 0

    def __init__(self, config: PwPGeometryPartialHardlockConfig, *args, **kwargs):
        check_choice("vae_w_padding", config.pwp_vae_w_padding)
        check_choice("sphere_pos_emb", config.pwp_sphere_pos_emb)
        super().__init__(config, *args, **kwargs)
        self._pwp_setup_vae()

    def _pwp_expected_settings(self) -> dict[str, str]:
        return {
            "vae_w_padding": self.config.pwp_vae_w_padding,
            "sphere_pos_emb": self.config.pwp_sphere_pos_emb,
        }

    def _pwp_networks(self) -> list[torch.nn.Module]:
        # Inference loads the EMA weights into the regular network; only that network is used.
        return [self.net]

    @torch.no_grad()
    def generate_samples_from_batch(self, data_batch: Dict, guidance: float = 1.5, seed: int = 1, **kwargs):
        """Apply latent rotation around the network calls in the sampling loop."""
        if self.pwp_ensemble_weighting not in ("uniform", "border"):
            raise ValueError("pwp_ensemble_weighting must be uniform or border")
        if self.pwp_rotation_ensemble < 1 or (self.pwp_rotation_ensemble > 1 and not self.pwp_latent_rotation):
            raise ValueError("pwp_rotation_ensemble must be >= 1 and needs latent rotation when > 1")
        if not self.pwp_latent_rotation:
            return super().generate_samples_from_batch(data_batch, guidance=guidance, seed=seed, **kwargs)
        if self.net.is_context_parallel_enabled:
            raise ValueError("Latent rotation needs the whole latent on one GPU (no context parallelism).")
        if not hasattr(self.net, "pwp_token_roll"):
            raise TypeError(f"Latent rotation needs the PwP network, got {type(self.net).__name__}")
        rotation = RotationSchedule(seed, self.net.patch_spatial)
        self._pwp_rotation = rotation
        try:
            samples = super().generate_samples_from_batch(data_batch, guidance=guidance, seed=seed, **kwargs)
        finally:
            self._pwp_rotation = None
        log.info(f"PwP latent rotation: roll per step in latent columns {rotation.shifts}")
        return samples

    def get_velocity_fn_from_batch(self, data_batch: Dict, guidance: float = 1.5, is_negative_prompt: bool = False):
        velocity_fn = super().get_velocity_fn_from_batch(data_batch, guidance, is_negative_prompt=is_negative_prompt)
        rotation = self._pwp_rotation
        if rotation is None:
            return velocity_fn

        def rotated_velocity_fn(
            noise: torch.Tensor, noise_x: torch.Tensor, timestep: torch.Tensor, **step_kwargs
        ) -> torch.Tensor:
            # One roll per sampler step, shared by the conditional and unconditional calls.
            self._pwp_latent_roll = rotation.next(noise_x.shape[-1])
            try:
                if self.pwp_rotation_ensemble == 1:
                    return velocity_fn(noise, noise_x, timestep, **step_kwargs)
                shifts = ensemble_shifts(
                    noise_x.shape[-1], rotation.patch, self.pwp_rotation_ensemble, self._pwp_latent_roll
                )
                log.info(f"PwP rotation ensemble: latent-column shifts {shifts}")
                weights = (
                    ensemble_border_weights(noise_x.shape[-1], shifts)
                    if self.pwp_ensemble_weighting == "border" else None
                )
                total = None
                for index, shift in enumerate(shifts):
                    self._pwp_latent_roll = shift
                    prediction = velocity_fn(noise, noise_x, timestep, **step_kwargs)
                    if weights is not None:
                        prediction = prediction * weights[index].to(device=prediction.device, dtype=prediction.dtype)
                    total = prediction if total is None else total + prediction
                return total / len(shifts) if weights is None else total
            finally:
                self._pwp_latent_roll = 0

        return rotated_velocity_fn

    def denoise(self, noise: torch.Tensor, xt_B_C_T_H_W: torch.Tensor, timesteps_B_T: torch.Tensor, condition):
        shift = self._pwp_latent_roll
        if shift == 0:
            return super().denoise(noise, xt_B_C_T_H_W, timesteps_B_T, condition)
        patch = self.net.patch_spatial
        # The network rolls its XYZ embedding with the tokens.
        self.net.pwp_token_roll = shift // patch
        try:
            return rotated_denoise(super().denoise, shift, patch, noise, xt_B_C_T_H_W, timesteps_B_T, condition)
        finally:
            self.net.pwp_token_roll = 0


__all__ = ["PwPGeometryPartialHardlockConfig", "PwPGeometryPartialHardlockModel"]
