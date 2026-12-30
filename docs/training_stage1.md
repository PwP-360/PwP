# Stage I training: `pwp_train.py stage1`

Stage I trains the general 360-degree prior (`PwP-Stage1-360`) from the official Cosmos-Transfer2.5
depth checkpoint. Most users do not need it: start Stage II from the released `PwP-Stage1-360`
instead ([training_stage2.md](training_stage2.md)).

```bash
python pwp_train.py stage1 --data data/my_360/train --out runs/stage1 --dry_run
python pwp_train.py stage1 --data data/my_360/train --out runs/stage1
```

`--dry_run` prints the exact `torchrun` command and the resolved settings, then exits without
importing torch or downloading anything. `pwp_train.py` starts `torchrun` itself: run it with
`python`, never under `torchrun`.

## Data layout

`--data` points at one split folder of full 360-degree ERP videos:

```text
<split>/rgb_videos/<id>.mp4      target: the full ERP video (2:1), 93 frames
<split>/pcd_videos/<id>_pcd.mp4  point-cloud control video, same size and length
<split>/captions/<id>.json       {"caption": "..."}  (a <id>.txt file also works)
```

To create this layout from your own 360-degree videos, run `pwp_prepare_data.py` with
`erp_video` manifest rows. See [Stage I clips from 360-degree videos](data_preparation.md#stage-i-clips-from-360-degree-videos).

The loader resizes videos to 1280x640. Start each caption with
`A realistic high-quality 360-degree equirectangular video.`

Dataset credit for `PwP-Stage1-360`: 360-1M by Wallingford et al.

## Mask pool

Stage I hides part of the first frame and of the PCD video with an "any-view" mask, so the model
learns to complete a partial observation. A new mask is drawn for every (epoch, video) from weighted
families (`scripts/pwp_geometry/anyview_mask_sampler_config.json`):

| Family | Weight | What is visible |
|---|---|---|
| `driving_real` | 10 | real car-camera masks, read from `<mask_pool>/train/driving_real/*.png` |
| `driving_front` | 15 | one forward car camera |
| `driving_multi` | 15 | car rigs of 3 to 7 cameras, 0 to 3 dropped |
| `single_camera` | 25 | one rectangular camera in any direction, FOV and aspect |
| `fisheye` | 5 | one 150 to 220 degree fisheye |
| `multi_camera` | 10 | 2 to 6 cameras in any directions |
| `partial_pano` | 5 | a 90 to 270 degree wide band |
| `pano_holes` | 2 | a full 360 with holes |
| `near_black` | 5 | almost nothing |
| `no_mask` | 8 | everything |

Only `driving_real` needs files. The repository ships 200 train and 50 val masks in
`assets/mask_pool/`, which is used by default. Use `--mask_pool DIR` to point to your own folder
with the same layout: 512x1024 PNG masks (255 = visible, 0 = hidden) in
`<mask_pool>/<split>/driving_real/`. Every other family is generated from camera parameters. Camera families can also lose a few objects inside the view (probability 0.4).
The sampler code is `cosmos_transfer2/_src/transfer2/pwp_geometry/anyview_masks.py`.

## Recipe defaults

| Setting | Default | Option |
|---|---|---|
| start | weights only, official Cosmos-Transfer2.5 depth checkpoint (`nvidia/Cosmos-Transfer2.5-2B`, gated) | `--init cosmos-transfer2.5-depth` or a local `.pt` |
| learning rate | 1e-4 | `--lr` |
| steps | 1250 | `--max_steps` |
| checkpoint interval | 625 | `--save_every` |
| GPUs | 8 | `--gpus` |
| seed | 0 | `--seed` |
| logging | Weights & Biases off | `--wandb online` |
| rendezvous port | 29501 | `--master_port` |

Fixed: the PwP method (sphere-area loss, circular VAE padding, XYZ position embedding), frame size
1280x640, batch 1 per GPU, context parallel 1, masked PCD and first frame, full RGB target.

## 8 GPUs or 1 GPU

Each step, each GPU trains on one 93-frame clip, so the effective batch is `--gpus` clips per step and
one epoch is `floor(clips / gpus)` steps. To train for E epochs and save once per epoch, set
`--max_steps` to `E * floor(clips / gpus)` and `--save_every` to `floor(clips / gpus)`.
Changing `--gpus` changes the effective batch and may require adjusting the learning rate.

## Outputs, resume and conversion

Checkpoints are written to `<out>/cosmos_transfer2_posttrain/pwp_geometry/stage1_pwp/checkpoints/iter_<N>/`
and the console log to `<out>/pwp_train_stage1.log`. Resume and conversion work as for Stage II
([training_stage2.md](training_stage2.md#resume)): repeat every option of the run you resume
(including `--mask_pool`) and replace `--init` with `--resume`. Run a converted Stage I checkpoint with
`--preset PwP-Stage1-360`:

```bash
python pwp_run.py --model runs/stage1/converted/model_ema_bf16.pt --preset PwP-Stage1-360 --erp my_panorama.jpg --prompt "A realistic high-quality 360-degree equirectangular video. A city street." --out outputs/my_stage1
```
