# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.

"""Single-GPU inference with the PwP sampler (rotation ensemble), hardlock and no video path.

Same arguments as inference_partial_hardlock_no_video_path.py plus

    --method pwp                          method of the checkpoint (default pwp; checked against the checkpoint stamp)
    --pwp-frame-size 1280x640             the training frame size (default); replaces the JSON "resolution"
    --pwp-mask-pcd                        PCD control black outside the frame-0 hardlock mask, as in Stage 1 training

Use with --experiment pwp_geometry_inference_hardlock --config-file cosmos_transfer2/pwp_geometry_config.py.
"""

from pathlib import Path
from typing import Annotated, Literal, Union

import pydantic
import tyro
from cosmos_oss.init import cleanup_environment, init_environment, init_output_dir

from cosmos_transfer2.config import (
    BlurConfig,
    DepthConfig,
    EdgeConfig,
    SegConfig,
    SetupArguments,
    handle_tyro_exception,
    is_rank0,
)
from cosmos_transfer2.config_no_video_path import (
    InferenceArgumentsNoVideoPath,
    InferenceOverridesNoVideoPath,
)

ControlUnion = Annotated[
    Union[
        Annotated[EdgeConfig, tyro.conf.subcommand("edge")],
        Annotated[DepthConfig, tyro.conf.subcommand("depth")],
        Annotated[BlurConfig, tyro.conf.subcommand("vis")],
        Annotated[SegConfig, tyro.conf.subcommand("seg")],
    ],
    tyro.conf.ConsolidateSubcommandArgs,
]


class Args(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    input_files: Annotated[list[Path], tyro.conf.arg(aliases=("-i",))]
    """Path(s) to the inference parameter file(s)."""

    method: str = "pwp"
    """Method of the checkpoint: pwp. It is checked against the method stamp stored in the checkpoint."""

    pwp_frame_size: Literal["1280x640"] = "1280x640"
    """Frame size of the training (1280x640): the 2:1 inputs are read at 1280x640 (no stretch)."""

    pwp_mask_pcd: bool = False
    """Make the PCD control black outside the frame-0 hardlock mask (not eroded) in every frame, as in Stage 1 training."""

    setup: SetupArguments
    """Setup arguments. These can only be provided via CLI."""

    overrides: InferenceOverridesNoVideoPath
    """Inference parameter overrides. These can either be provided in the input json file or via CLI."""

    control: ControlUnion = EdgeConfig()
    """Control help. Run control:edge --help for more information about edge etc."""


def main(args: Args):
    from cosmos_transfer2._src.transfer2.pwp_geometry.method import check_public_checkpoint, public_method

    method = public_method(args.method)
    inference_samples, batch_hint_keys = InferenceArgumentsNoVideoPath.from_files(
        args.input_files, overrides=args.overrides
    )
    init_output_dir(args.setup.output_dir, profile=args.setup.profile)

    from cosmos_transfer2.inference_pwp_hardlock_no_video_path import Control2WorldInferencePwPHardlockNoVideoPath

    inference = Control2WorldInferencePwPHardlockNoVideoPath(
        args.setup,
        batch_hint_keys=batch_hint_keys,
        pwp_vae_w_padding=method.vae_w_padding,
        pwp_sphere_pos_emb=method.sphere_pos_emb,
        pwp_frame_size=args.pwp_frame_size,
        pwp_mask_pcd=args.pwp_mask_pcd,
    )
    # The model checks only the switches inference uses; the method itself must be pwp as well.
    check_public_checkpoint(inference.inference_pipeline.pwp_checkpoint_method, "The --checkpoint-path checkpoint")
    inference.generate(inference_samples, output_dir=args.setup.output_dir)


if __name__ == "__main__":
    init_environment()

    try:
        args = tyro.cli(
            Args,
            description=__doc__,
            console_outputs=is_rank0(),
            config=(tyro.conf.OmitArgPrefixes,),
        )
    except Exception as e:
        handle_tyro_exception(e)

    main(args)
    cleanup_environment()
