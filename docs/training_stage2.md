# Stage II training: `pwp_train.py stage2`

Stage II adapts PwP to one camera domain, for example your car rig. It starts from the released
`PwP-Stage1-360` and trains on clips made by `pwp_prepare_data.py`
([data_preparation.md](data_preparation.md)).

```bash
python pwp_train.py stage2 --data data/my_rig/train --init PwP-Stage1-360 --out runs/my_rig --dry_run
python pwp_train.py stage2 --data data/my_rig/train --init PwP-Stage1-360 --out runs/my_rig
```

`--dry_run` prints the exact `torchrun` command and the resolved settings, then exits without
importing torch or downloading anything. `pwp_train.py` starts `torchrun` itself: run it with
`python`, never under `torchrun`.

## Start: `--init` or `--resume`

| Option | Meaning |
|---|---|
| `--init PwP-Stage1-360` | weights-only start from the released Stage I EMA weights, downloaded and SHA-256-checked. The current repo id also works |
| `--init path/to/model_ema_bf16.pt` | weights-only start from a local converted checkpoint. It must carry the `pwp` method stamp; this is checked at launch |
| `--resume CKPT_DIR` | continue an interrupted run (below) |

`--data` must contain `rgb_videos/`, `pcd_videos/`, `mask/` and `prompts/` (the output of
`pwp_prepare_data.py`). A fresh start refuses an `--out` that already holds a `stage2_pwp/checkpoints`
folder: use `--resume` or a new `--out`.

## Recipe defaults

These are the defaults for `pwp_train.py stage2`.

| Setting | Default | Option |
|---|---|---|
| learning rate | 2e-5 (AdamW, 100-step warm-up) | `--lr` |
| steps | 1120 | `--max_steps` |
| LR cycle | follows `--max_steps` | (automatic) |
| checkpoint interval | 280 | `--save_every` |
| GPUs | 8 | `--gpus` |
| seed | 0 | `--seed` |
| logging | Weights & Biases off | `--wandb online` |
| rendezvous port | 29501 | `--master_port` |

Fixed: the PwP method (sphere-area loss, circular VAE padding, XYZ position embedding), frame size
1280x640, batch 1 per GPU, context parallel 1. The PCD control is not masked, and the loss is computed
on valid target pixels only (the white part of `mask/<id>_mask.mp4`).

## Steps, batch and GPUs

Each step, each GPU trains on one 93-frame clip, so the effective batch is `--gpus` clips per step and
one epoch is `floor(clips / gpus)` steps. To train for E epochs and save once per epoch, set
`--max_steps` to `E * floor(clips / gpus)` and `--save_every` to `floor(clips / gpus)`.
Changing `--gpus` changes the effective batch and may require adjusting the learning rate.

## Outputs

```text
<out>/pwp_train_stage2.log                                            console log
<out>/pwp_train_args.json                                             options of the first start (checked by --resume)
<out>/cosmos_transfer2_posttrain/pwp_geometry/stage2_pwp/checkpoints/
    iter_000000280/                                                   full training state (model/, optim/, ...)
    iter_000000560/
    latest_checkpoint.txt                                             name of the newest iter_<N> folder
```

## Resume

Repeat every option of the run you resume and replace `--init` with `--resume` and the newest
checkpoint folder of the same `--out`. For the default 8-GPU run above:

```bash
python pwp_train.py stage2 --data data/my_rig/train --resume runs/my_rig/cosmos_transfer2_posttrain/pwp_geometry/stage2_pwp/checkpoints/iter_000000560 --out runs/my_rig
```

- Omitted options use the tool defaults (8 GPUs, 1120 steps). Changing `--gpus` changes the number
  of processes and the effective batch. Changing `--max_steps` changes the LR cycle
  (`scheduler.cycle_lengths=[max_steps]`) and the end of the run.
- The first start saves its options to `<out>/pwp_train_args.json`. `--resume` refuses to start
  when `--gpus`, `--max_steps`, `--lr` or `--save_every` differ from that file. Also repeat `--seed`
  and `--wandb` if you changed them.
- The run continues at the saved iteration with the model, EMA, optimizer and scheduler state.
- The folder must be the one named in `latest_checkpoint.txt`, inside the job folder of `--out`.
- The data order and the random number streams restart at resume time. The resumed run therefore
  sees a different clip order than an uninterrupted run and is not bit-identical to it.

## Convert a checkpoint for inference

Training writes distributed (DCP) checkpoints. Convert one to a single file with
`scripts/convert_distcp_to_pt.py`. Run it with `python` inside the activated environment. Do not use
`uv run --script` (it builds a separate environment).

```bash
ckpt_dir=runs/my_rig/cosmos_transfer2_posttrain/pwp_geometry/stage2_pwp/checkpoints
python scripts/convert_distcp_to_pt.py "$ckpt_dir/$(cat "$ckpt_dir/latest_checkpoint.txt")/model" runs/my_rig/converted
```

This writes `model.pt`, `model_ema_fp32.pt` and `model_ema_bf16.pt` to the output folder. Use
`model_ema_bf16.pt`.

## Run your Stage II model

```bash
python pwp_run.py --model runs/my_rig/converted/model_ema_bf16.pt --preset PwP-Stage2-Driving \
  --cameras my_capture/FRAME.json --rig_json my_data/rig.json \
  --prompt "A realistic high-quality 360-degree equirectangular video. A car drives on a road." \
  --out outputs/my_rig
```

Use `--preset PwP-Stage2-Driving` with a local Stage II checkpoint. The preset selects unmasked
point-cloud control, 35 steps, guidance 7.0, seed 2025 and erosion 8.
