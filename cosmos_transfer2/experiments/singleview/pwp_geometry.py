# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by The PwP Authors (2026).

"""PwP experiments: Stage 1 and Stage 2 training and the partial-hardlock inference.

Copy the base configuration and set the PwP model, dataset, sampler, job identifiers and record fields.
The sampler shuffles videos each epoch and Stage 1 draws a mask per epoch and video.
Set the method switches and frame size explicitly:

    model.config.pwp_area_loss=sphere_area
    model.config.pwp_vae_w_padding=circular
    model.config.pwp_sphere_pos_emb=xyz
    model.config.pwp_frame_size=1280x640

``dataloader_train.dataset.resolution`` follows the frame size (``pwp_erp_1280x640``).
``job.name`` is derived from them, e.g. ``stage1_pwp`` or ``stage2_pwp``.
"""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_transfer2.experiments.singleview.cosmos_singleview_example import (
    transfer2_singleview_posttrain_pcd_rgb_image_context_example,
)
from cosmos_transfer2.experiments.singleview.cosmos_singleview_partial_hardlock import (
    transfer2_singleview_partial_hardlock_pcd_rgb_image_context_example,
)
from cosmos_transfer2.experiments.singleview.cosmos_singleview_target_loss_mask import (
    transfer2_singleview_posttrain_pcd_masked_rgb_target_loss_mask,
)

PWP_JOB_GROUP = "pwp_geometry"
_PWP_DATA = "cosmos_transfer2._src.transfer2.pwp_geometry.data"
_METHOD_ARGS = (
    "${model.config.pwp_area_loss},${model.config.pwp_vae_w_padding},${model.config.pwp_sphere_pos_emb},"
    "${model.config.pwp_frame_size}"
)


def _set_default(defaults: list, group: str, name: str) -> None:
    """Replace the ``override /<group>`` entry of a defaults list (or append it)."""
    key = f"override /{group}"
    for index, entry in enumerate(defaults):
        if isinstance(entry, dict) and key in entry:
            defaults[index] = {key: name}
            return
    defaults.append({key: name})


def _training_experiment(base: dict, stage: str, target_loss_mask: bool, data_train: str | None) -> dict:
    experiment = copy.deepcopy(base)
    _set_default(experiment["defaults"], "model", "fsdp_control_vace_rectified_flow_pwp_geometry")
    if data_train is not None:
        _set_default(experiment["defaults"], "data_train", data_train)
    experiment["job"]["group"] = PWP_JOB_GROUP
    experiment["job"]["name"] = f"${{pwp_run_name:{stage},{_METHOD_ARGS}}}"
    experiment["dataloader_train"]["dataset"]["resolution"] = "${pwp_dataset_resolution:${model.config.pwp_frame_size}}"
    # New video order every epoch; stage 1 also draws its mask from (seed, epoch, video). See pwp_geometry/data.py.
    if stage == "stage1":
        experiment["dataloader_train"]["dataset"]["_target_"] = _PWP_DATA + ".PwPSingleViewTransferDatasetMask"
    experiment["dataloader_train"]["sampler"] = {
        "_target_": _PWP_DATA + ".PwPEpochShuffleSampler",
        "dataset": "${dataloader_train.dataset}",
        "seed": "${trainer.seed}",
        "yield_epoch": stage == "stage1",
        # A resume command (load_path=.../iter_<N>, load_training_state=True) continues at iteration N's epoch.
        "load_path": "${checkpoint.load_path}",
        "load_training_state": "${checkpoint.load_training_state}",
        "batch_size": "${dataloader_train.batch_size}",
        "grad_accum_iter": "${trainer.grad_accum_iter}",
    }
    experiment["model"]["config"].update(
        pwp_target_loss_mask=target_loss_mask,
        # Only written to the run record (<job dir>/pwp_run_records.jsonl).
        pwp_record_job_path="${job.project}/${job.group}/${job.name}",
        pwp_record_load_path="${checkpoint.load_path}",
        pwp_record_dataset_dir="${dataloader_train.dataset.dataset_dir}",
    )
    return experiment


# Stage 1: general-domain 360° videos, mask-pool first frame + masked PCD, full RGB target.
pwp_geometry_stage1 = _training_experiment(
    transfer2_singleview_posttrain_pcd_rgb_image_context_example,
    stage="stage1",
    target_loss_mask=False,
    data_train="example_singleview_train_data_depth_mask",
)

# Stage 2: target-domain perspective-derived partial panoramas, loss on valid target pixels only.
pwp_geometry_stage2 = _training_experiment(
    transfer2_singleview_posttrain_pcd_masked_rgb_target_loss_mask,
    stage="stage2",
    target_loss_mask=True,
    data_train=None,
)

# Inference: partial hardlock (no-video-path pipeline) with the PwP DiT and VAE. The two switches that matter at
# inference are set by scripts/pwp_infer_cli.py from its --method argument.
pwp_geometry_inference_hardlock = copy.deepcopy(transfer2_singleview_partial_hardlock_pcd_rgb_image_context_example)
_set_default(
    pwp_geometry_inference_hardlock["defaults"],
    "model",
    "fsdp_control_vace_rectified_flow_pwp_geometry_partial_hardlock",
)
pwp_geometry_inference_hardlock["job"]["group"] = PWP_JOB_GROUP
pwp_geometry_inference_hardlock["job"]["name"] = "pwp_geometry_inference_hardlock"


cs = ConfigStore.instance()
for _name, _experiment in (
    ("pwp_geometry_stage1", pwp_geometry_stage1),
    ("pwp_geometry_stage2", pwp_geometry_stage2),
    ("pwp_geometry_inference_hardlock", pwp_geometry_inference_hardlock),
):
    cs.store(group="experiment", package="_global_", name=_name, node=_experiment)


__all__ = ["pwp_geometry_inference_hardlock", "pwp_geometry_stage1", "pwp_geometry_stage2"]
