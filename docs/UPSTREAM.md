# Upstream base

PwP is built on [NVIDIA Cosmos-Transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5), licensed under the Apache License 2.0 (see `LICENSE`).

- Upstream commit `93a76bd`.
- This repository holds only the upstream files that the PwP inference and training paths need. Every upstream file that is not listed below is byte-identical to `93a76bd` and has the same file mode.
- NVIDIA SPDX copyright and license headers are kept in every copied file.
- Change notice (Apache License 2.0, section 4(b)): every file below that carries the NVIDIA header has the line `# Modified by The PwP Authors (2026).` directly under its SPDX lines.
- The files added by PwP under `cosmos_transfer2/_src/transfer2/pwp_geometry/`, `scripts/pwp_infer_cli.py` are PwP code and carry the PwP header (`# SPDX-License-Identifier: Apache-2.0`, `# Copyright (c) 2026 The PwP Authors.`). The other added files derive from upstream files (variant pipelines, models, datasets, configs, experiments) and keep the NVIDIA header with the change notice.

## Files that differ from `93a76bd`

| File | Status |
|---|---|
| `cosmos_transfer2/_src/transfer2/configs/vid2vid_transfer/config.py` | modified upstream |
| `cosmos_transfer2/_src/transfer2/datasets/augmentor_provider.py` | modified upstream |
| `cosmos_transfer2/_src/transfer2/datasets/augmentors/video_parsing.py` | modified upstream |
| `cosmos_transfer2/_src/transfer2/datasets/local_datasets/singleview_dataset.py` | modified upstream |
| `cosmos_transfer2/_src/transfer2/models/vid2vid_model_control_vace.py` | modified upstream |
| `cosmos_transfer2/_src/transfer2/models/vid2vid_model_control_vace_rectified_flow.py` | modified upstream |
| `cosmos_transfer2/experiments/singleview/cosmos_singleview_example.py` | modified upstream |
| `scripts/convert_distcp_to_pt.py` | modified upstream. Run with `python`. |
| `cosmos_transfer2/_src/transfer2/configs/vid2vid_transfer/defaults/dataloader_local_mask.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/configs/vid2vid_transfer/defaults/dataloader_local_target_loss_mask.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/configs/vid2vid_transfer/defaults/model_pwp_geometry.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/datasets/local_datasets/singleview_dataset_mask.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/datasets/local_datasets/singleview_dataset_target_loss_mask.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/inference/inference_pipeline_partial_hardlock.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/inference/inference_pipeline_partial_hardlock_no_video_path.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/models/vid2vid_model_control_vace_rectified_flow_partial_hardlock.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/__init__.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/anyview_masks.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/area_weight.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/data.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/frame_size.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/inference_model.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/inference_pipeline.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/inference_techniques.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/masks.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/method.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/model.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/network.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/sphere_pos_emb.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/pwp_geometry/vae_circular.py` | added by PwP |
| `cosmos_transfer2/_src/transfer2/utils/target_loss_mask.py` | added by PwP |
| `cosmos_transfer2/config_no_video_path.py` | added by PwP |
| `cosmos_transfer2/experiments/singleview/cosmos_singleview_partial_hardlock.py` | added by PwP |
| `cosmos_transfer2/experiments/singleview/cosmos_singleview_target_loss_mask.py` | added by PwP |
| `cosmos_transfer2/experiments/singleview/pwp_geometry.py` | added by PwP |
| `cosmos_transfer2/inference_partial_hardlock_no_video_path.py` | added by PwP |
| `cosmos_transfer2/inference_pwp_hardlock_no_video_path.py` | added by PwP |
| `cosmos_transfer2/pwp_geometry_config.py` | added by PwP |
| `scripts/pwp_geometry/anyview_mask_sampler_config.json` | added by PwP |
| `scripts/pwp_infer_cli.py` | added by PwP |

## Moved without changes

| File in this repository | Upstream file |
|---|---|
| `THIRD_PARTY_LICENSES/cosmos-transfer2.5_ATTRIBUTIONS.md` | `ATTRIBUTIONS.md` |

## Release-owned files

| File | Purpose |
|---|---|
| `pyproject.toml` | dependency specification |
| `uv.lock` | dependency lockfile |
| `.gitignore` | Git ignore rules |
| `README.md` | quickstart and usage |
| `docs/inference.md` | inference options and input formats |
| `docs/data_preparation.md`, `docs/faq.md`, `docs/training_stage1.md`, `docs/training_stage2.md` | preparation and training guides, troubleshooting |
| `docs/UPSTREAM.md` | upstream code and attribution |
| `NOTICE` | licenses and notices |
| `install.sh` | environment setup |
| `pwp_run.py`, `pwp_prepare_data.py`, `pwp_train.py`, `pwp_demo.py` | command-line entry points |
| `pwp/` | PwP package |
| `examples/` | usage examples and input templates |
| `assets/` | README figures and the Stage I `driving_real` masks (`assets/mask_pool/`) |
| `scripts/fetch_360_1m.py`, `scripts/erp_clip_poses.py` | example input fetching and example camera poses |
| `sr/` | optional 4K super-resolution (own environment, README and NOTICE) |
| `THIRD_PARTY_LICENSES/Pi3_LICENSE` | license of the Pi3 dependency |
| `THIRD_PARTY_LICENSES/NVIDIA_Open_Model_License.md`, `THIRD_PARTY_LICENSES/Qwen2.5-VL-7B-Instruct_Apache-2.0.md`, `THIRD_PARTY_LICENSES/Waymo_Dataset_License_NonCommercial.md`, `THIRD_PARTY_LICENSES/Argoverse2_CC-BY-NC-SA-4.0.md` | new; licence texts of the model, the captioner and the datasets |
