<h1 align="center">PwP: Panoramas without Panoramas<br>Camera-Controlled 360° Video from Any View<br>via Perspective-Only Adaptation</h1>

<p align="center">
  <a href="https://louisonlu.github.io/">Louison Lu</a><sup>1*</sup>&nbsp;&nbsp;
  <a href="https://www.linkedin.com/in/qi-pan-179050384/">Qi Pan</a><sup>1*</sup>&nbsp;&nbsp;
  <a href="https://koi953215.github.io/">Ting-Hsuan Chen</a><sup>1*&Dagger;</sup>&nbsp;&nbsp;
  <a href="https://scholar.google.com/citations?user=cL4bNBwAAAAJ">Xinyu Huang</a><sup>2</sup>&nbsp;&nbsp;
  <a href="https://hewenbin.github.io/">Wenbin He</a><sup>2</sup>
  <br>
  <a href="https://henryzhangzhy.github.io/">Hengyuan Zhang</a><sup>2</sup>&nbsp;&nbsp;
  <a href="https://choyingw.github.io/">Cho-Ying Wu</a><sup>2&sect;</sup>&nbsp;&nbsp;
  <a href="https://yuewang.xyz/">Yue Wang</a><sup>1</sup>&nbsp;&nbsp;
  <a href="https://www.liu-ren.com/">Liu Ren</a><sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>University of Southern California&nbsp;&nbsp;&nbsp;<sup>2</sup>Bosch Research
  <br>
  <sup>*</sup>Equal contribution&nbsp;&nbsp;&nbsp;<sup>&Dagger;</sup>Project lead&nbsp;&nbsp;&nbsp;<sup>&sect;</sup>Project supervisor
</p>

<p align="center">
  <a href="https://pwp-360.github.io/"><img src="https://img.shields.io/badge/Project-Page-2f6db5?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.46997"><img src="https://img.shields.io/badge/arXiv-2612.46997-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2612.46997"></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="PwP teaser">
</p>

> [!NOTE]
> - [`pwp_run.py`](pwp_run.py): 360-degree video from an ERP panorama, one perspective image or one multi-camera frame.
> - [`pwp_demo.py`](pwp_demo.py): a local web demo with the main options.
> - [`pwp_prepare_data.py`](pwp_prepare_data.py) and [`pwp_train.py`](pwp_train.py): data preparation and Stage I / Stage II training.
> - [`sr/`](sr/): optional 4K super-resolution of the output.
> - [`examples/`](examples/): inputs, camera poses and prompts for every Quickstart example.
>
> Video results are on the [project page](https://pwp-360.github.io/).

## Abstract

Though diffusion models can generate 360° equirectangular projection (ERP) videos, adapting them to
specific target domains, such as driving scenes, remains challenging due to the scarcity of 360° ERP
videos in such domains, whereas calibrated perspective multi-view videos are abundant. We introduce
**PwP**, a two-stage framework for 360° video generation that adapts to a target domain without
complete target-domain panoramas. Stage I learns a panoramic prior from curated general-domain 360°
videos and trains the model to generate complete ERP videos from partial initial observations with
camera control. Stage II adapts this prior with target-domain perspective multi-view videos only. PwP
accepts diverse initial observations at inference, from a single perspective view to a full ERP, and
generates a full 360° ERP video. Extensive experiments show that PwP attains the state of the art
compared with prior 360° video generation on either target-domain or general-domain evaluation with
explicit performance gain at nearly all metrics, showing our framework successfully adapts 360°
generation to the target driving domain using only its perspective videos.

## Overview

<p align="center">
  <img src="assets/overview.jpg" width="100%" alt="PwP inference pipeline">
</p>

- **Stage I** learns a general 360-degree prior: a camera-controlled video model trained on
  general-domain 360-degree videos (360-1M) to complete a full ERP video from a partial first frame.
- **Stage II** adapts that prior to a target domain with perspective multi-camera videos only, for
  example the camera rig of a car. No 360-degree video from the target domain is needed for training
  or inference.

This repository releases `PwP-Stage1-360` and a driving-domain Stage II, `PwP-Stage2-Driving`,
which every demo below uses. To adapt PwP to your own domain,
train a Stage II from `PwP-Stage1-360` on your own rig videos
([Train your own Stage II](#train-your-own-stage-ii)).

How it works: the input can be an ERP panorama, one perspective photo, or one synchronized frame of a
multi-camera rig. PwP lifts it to a point cloud with Pi3 and renders that cloud along a camera
trajectory. A fine-tuned NVIDIA Cosmos-Transfer2.5-2B model then generates the video from three
inputs: the observation, the rendered point-cloud video (the control signal) and a text prompt. The
prompt is optional: without `--prompt` or `--prompt_file`, PwP captions the observation
automatically with Qwen2.5-VL-7B-Instruct. The output is a 1024x512 ERP video (93 frames, 10 fps).

Built on NVIDIA Cosmos.

## Contents

- [Quickstart](#quickstart)
- [Model Zoo](#model-zoo)
- [Train your own Stage II](#train-your-own-stage-ii)
- [Optional: 4K super-resolution](#optional-4k-super-resolution)
- [Documentation](#documentation)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Quickstart

Requirements: Linux x86_64, an NVIDIA GPU with at least 64 GB of memory for inference, the NVIDIA driver,
[uv](https://docs.astral.sh/uv/), and a Hugging Face account.

```bash
bash install.sh                 # creates .venv with the CUDA 12.8 build
source .venv/bin/activate
hf auth login                   # your Hugging Face token
```

The first run downloads model weights from Hugging Face. Before it, log in on Hugging Face with the
same account as `hf auth login` and click "Agree and access repository" on these three gated pages:

- [nvidia/Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) (tokenizer)
- [nvidia/Cosmos-Guardrail1](https://huggingface.co/nvidia/Cosmos-Guardrail1) (safety guardrails,
  on by default)
- [nvidia/Cosmos-Transfer2.5-2B](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B): only for
  Stage I training with the default `--init`; inference does not use it.

These are public and need no click: [nvidia/Cosmos-Reason1-7B](https://huggingface.co/nvidia/Cosmos-Reason1-7B)
(text encoder), and [Qwen/Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) and
[google/siglip-so400m-patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384)
(used by the guardrails).

A 401 or 403 error during the first run means a page above is not accepted yet or `hf auth login` is
missing.

Cosmos safety guardrails are on by default; `--disable_guardrails` turns them off. Read the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
condition in [NOTICE](NOTICE) first.

Never use `uv run` in this repository: it re-syncs the environment without the CUDA extra. See
[docs/faq.md](docs/faq.md).

### 1. 360-1M panorama

Fetch frame 0 with `yt-dlp`, `ffmpeg` and `ffprobe` on your PATH, then run PwP.

```bash
python -m scripts.fetch_360_1m \
  --id doKpo7akhFs \
  --start 2982 \
  --out inputs/full_view_example1

python pwp_run.py \
  --erp inputs/full_view_example1/frame0.png \
  --poses examples/full_view_example1/poses.json \
  --prompt_file examples/full_view_example1/prompt.txt \
  --model PwP-Stage2-Driving \
  --erode_px 0 \
  --out outputs/full_view_example1
```

### 2. One perspective image

```bash
python pwp_run.py \
  --image examples/single_view_example1/image.jpg \
  --rig_json examples/single_view_example1/rig.json \
  --poses examples/single_view_example1/poses.json \
  --prompt_file examples/single_view_example1/prompt.txt \
  --model PwP-Stage2-Driving \
  --out outputs/single_view_example1
```

Without `--rig_json`, PwP estimates the FOV with Pi3.

### 3. Multi-camera rig

```bash
python pwp_run.py \
  --cameras examples/multi_view_example1/FRAME.json \
  --rig_json examples/multi_view_example1/rig.json \
  --poses examples/multi_view_example1/poses.json \
  --prompt_file examples/multi_view_example1/prompt.txt \
  --model PwP-Stage2-Driving \
  --out outputs/multi_view_example1
```

See the [examples](examples/README.md) for four more 360-1M scenes and where every example comes from.

### 4. Camera control

Use the same AV2 frame and caption with the recorded, left-turn, and straight trajectories.

```bash
python pwp_run.py \
  --cameras examples/camera_control_example1/FRAME.json \
  --rig_json examples/camera_control_example1/rig.json \
  --poses examples/camera_control_example1/poses_recorded.json \
  --prompt_file examples/camera_control_example1/prompt.txt \
  --model PwP-Stage2-Driving \
  --out outputs/camera_control_example1_recorded

python pwp_run.py \
  --cameras examples/camera_control_example1/FRAME.json \
  --rig_json examples/camera_control_example1/rig.json \
  --poses examples/camera_control_example1/poses_left_turn.json \
  --prompt_file examples/camera_control_example1/prompt.txt \
  --model PwP-Stage2-Driving \
  --out outputs/camera_control_example1_left_turn

python pwp_run.py \
  --cameras examples/camera_control_example1/FRAME.json \
  --rig_json examples/camera_control_example1/rig.json \
  --poses examples/camera_control_example1/poses_straight.json \
  --prompt_file examples/camera_control_example1/prompt.txt \
  --model PwP-Stage2-Driving \
  --out outputs/camera_control_example1_straight
```

### 5. Text editing

Fetch the frame once. Context mode uses it as an image reference so each prompt can change the scene.

```bash
python -m scripts.fetch_360_1m \
  --id gr0ziN4uWpc \
  --start 1932 \
  --out inputs/text_edit_example1

python pwp_run.py \
  --erp inputs/text_edit_example1/frame0.png \
  --poses examples/text_edit_example1/poses.json \
  --prompt_file examples/text_edit_example1/prompt_cloudy.txt \
  --frame0_mode context \
  --seed 2029 \
  --model PwP-Stage2-Driving \
  --out outputs/text_edit_example1_cloudy

python pwp_run.py \
  --erp inputs/text_edit_example1/frame0.png \
  --poses examples/text_edit_example1/poses.json \
  --prompt_file examples/text_edit_example1/prompt_snowy.txt \
  --frame0_mode context \
  --model PwP-Stage2-Driving \
  --out outputs/text_edit_example1_snowy

python pwp_run.py \
  --erp inputs/text_edit_example1/frame0.png \
  --poses examples/text_edit_example1/poses.json \
  --prompt_file examples/text_edit_example1/prompt_autumn.txt \
  --frame0_mode context \
  --model PwP-Stage2-Driving \
  --out outputs/text_edit_example1_autumn
```

### Your own data

```bash
python pwp_run.py \
  --erp my_panorama.jpg \
  --out outputs/erp_demo
```

Without `--prompt` or `--prompt_file`, PwP writes the prompt automatically.
The panorama must be 2:1 within 1%. Input images are resized automatically when the aspect ratio matches.

Use `--video` with a recording that starts at your input image to make the generated camera path follow
the recording. Without a recording, use `--poses` for a custom path or `--trajectory` for a preset.
The presets include forward driving (the default), left and right turns, left and right lane
changes, backward travel, and an in-place rotation.

```bash
python pwp_run.py \
  --erp frame0.png \
  --video recording.mp4 \
  --out outputs/recorded_path
```

### Web demo

A local web page with the main options (input type, rig, camera trajectory, prompt, model and seed). It
uses the same validation and run code as `pwp_run.py`.

```bash
python pwp_demo.py    # then open http://localhost:7860
```

It listens on localhost only and runs one job at a time. Each request writes its four output files to
`outputs/demo/<id>/result/`. The CLI options the page does not have (such as `--frame0_mode` and
`--lock_steps`) are listed in [docs/inference.md](docs/inference.md#gradio-demo).

### Outputs and runtime

Each run writes four files to `--out`:

| File | Content |
|---|---|
| `pwp.mp4` | generated 360-degree video, 1024x512, 93 frames, 10 fps |
| `pcd.mp4` | rendered point-cloud control video, 1024x512 |
| `comparison.mp4` | 2048x512, point cloud left, PwP right |
| `record.json` | every setting, input hash, model hash and software version of the run |

Inference needs a GPU with at least 64 GB of memory. A run takes roughly 20–25 minutes on a recent 80–96 GB GPU. The first run takes longer because it compiles kernels and downloads the NVIDIA components listed above, the 5.5 GB PwP checkpoint and the Pi3 weights.

PwP adds `A realistic high-quality 360-degree equirectangular video.` to the start of your prompt if it is missing; the model needs it to produce a 360-degree video.

Details: [docs/inference.md](docs/inference.md).

For multi-camera and single-image inputs, PwP also asks the model not to draw the ego vehicle's hood or roof; panoramas keep their own car body. `--negative_prompt TEXT` appends your own terms to the negative prompt.

| Option | Frame-0 handling |
|---|---|
| `--frame0_mode hardlock` (default) | Keeps the observed part of the input in the first frame |
| `--frame0_mode context` | Uses the input as a reference only, so the prompt can change the scene |
| `--lock_steps N [N ...]` | Hardlock only: how many of the 35 denoising steps keep the input (0-35, default 20). Fewer = smoother first frame, more = closer to the input. Several values (e.g. `--lock_steps 15 20 25`) reuse one preparation and write `lock_steps_N/` |

Use `hardlock` (default) to faithfully reproduce a real scene: the observed part of frame 0 stays as in the input, while the prompt shapes only the unobserved part and later frames. Use `context` to edit or restyle a scene: the observation guides appearance but is not locked, so the prompt can change details such as weather, season, or style, and frame 0 is less faithful to the input.

## Model Zoo

Both files are downloaded and checked (sha256) on first use.

| Name | Hugging Face repo | File | sha256 (first 12) |
|---|---|---|---|
| `PwP-Stage1-360` (default) | `LouisonLu/PwP-Stage1-360` | `PwP-Stage1-360.pt` | `0007bf6ba775` |
| `PwP-Stage2-Driving` | `LouisonLu/PwP-Stage2-Driving` | `PwP-Stage2-Driving.pt` | `bf0cb4ee0aa0` |

- `PwP-Stage1-360`: general 360-degree prior trained on 360-1M by Wallingford et al.
- `PwP-Stage2-Driving`: driving domain, initialised from `PwP-Stage1-360` and trained on the Waymo Open Dataset
  (End-to-End and Perception) and Argoverse 2. Use it for car camera rigs.

## Train your own Stage II

Adapt PwP to your own camera rig from synchronized multi-camera videos and their calibration.

```bash
# 1. videos + calibration -> training clips (layout and checks: docs/data_preparation.md)
python pwp_prepare_data.py \
  --manifest my_data/clips.jsonl \
  --rig_json my_data/rig.json \
  --prompts my_data/prompts.json \
  --out data/my_rig

# 2. Stage II from PwP-Stage1-360 (8 GPUs)
python pwp_train.py stage2 \
  --data data/my_rig/train \
  --init PwP-Stage1-360 \
  --out runs/my_rig

# 3. convert the newest checkpoint and run it
ckpt_dir=runs/my_rig/cosmos_transfer2_posttrain/pwp_geometry/stage2_pwp/checkpoints
python scripts/convert_distcp_to_pt.py "$ckpt_dir/$(cat "$ckpt_dir/latest_checkpoint.txt")/model" runs/my_rig/converted
python pwp_run.py \
  --model runs/my_rig/converted/model_ema_bf16.pt \
  --preset PwP-Stage2-Driving \
  --cameras my_capture/FRAME.json \
  --rig_json my_data/rig.json \
  --out outputs/my_rig \
  --prompt "A car drives on a road."
```

Recipes and resume: [docs/training_stage2.md](docs/training_stage2.md). Stage I from the Cosmos
depth checkpoint: [docs/training_stage1.md](docs/training_stage1.md).

## Optional: 4K super-resolution

`sr/` upscales a PwP video from 1024x512 to 3840x1920. PwP does not need it; use it only when you want a 4K result.
It has its own Python 3.10 environment, separate from `.venv` above, so the two never change each other's packages.

```bash
bash sr/install.sh  # once
source sr/.venv/bin/activate
python sr/sr_infer.py \
  --input outputs/erp_demo/pwp.mp4 \
  --output outputs/erp_demo/pwp_4k.mp4
```

| | Needed |
|---|---|
| GPU | one NVIDIA GPU with 96 GB of memory (recommended) |
| Disk | about 80 GB for the model files, downloaded on first use |
| Time | about 3.5 hours per 93-frame clip on one 96 GB GPU |
| Training your own SR model (optional) | your own 4K 360-degree clips and 60 to 65 GB of GPU memory per GPU |

Install, options and training: [sr/README.md](sr/README.md).

## Documentation

| Page | Topic |
|---|---|
| [docs/code_map.md](docs/code_map.md) | where the code lives |
| [docs/inference.md](docs/inference.md) | every `pwp_run.py` option, input formats, trajectories, outputs, demo |
| [docs/data_preparation.md](docs/data_preparation.md) | `pwp_prepare_data.py`: manifest, calibration, sampling, output layout |
| [docs/training_stage1.md](docs/training_stage1.md) | Stage I training |
| [docs/training_stage2.md](docs/training_stage2.md) | Stage II training, resume, conversion |
| [docs/faq.md](docs/faq.md) | known problems and their fixes |
| [docs/UPSTREAM.md](docs/UPSTREAM.md) | the Cosmos-Transfer2.5 base commit and changed files |
| [examples/README.md](examples/README.md) | how to place your own inputs; templates |
| [sr/README.md](sr/README.md) | optional 4K super-resolution: install, run, train |

## License

| Component | License |
|---|---|
| This code | Apache-2.0 ([LICENSE](LICENSE)) |
| PwP weights (both models) | NVIDIA Open Model License, plus non-commercial use only (see below) |
| `PwP-Stage2-Driving` weights, additionally | Waymo Dataset License Agreement for Non-Commercial Use; Argoverse 2 data under CC BY-NC-SA 4.0. No use in the operation of a vehicle and no use in production systems |
| Cosmos-Transfer2.5 code (base of this repository) | Apache-2.0 |
| Pi3 code (pip dependency, not vendored) | BSD-3-Clause ([THIRD_PARTY_LICENSES/Pi3_LICENSE](THIRD_PARTY_LICENSES/Pi3_LICENSE)) |
| Pi3 weights (downloaded at run time) | CC BY-NC 4.0 |
| Qwen2.5-VL-7B-Instruct (automatic prompt, when `--prompt` is not given) | Apache-2.0 |

Both PwP models are derived from NVIDIA Cosmos models and are released for non-commercial use only.

Waymo attribution for `PwP-Stage2-Driving`:

> This model was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset
> License Agreement for Non-Commercial Use, available at waymo.com/open/terms, and your access and use
> of such work are governed by the terms and conditions therein.

Licensed by NVIDIA Corporation under the NVIDIA Open Model License. Built on NVIDIA Cosmos. The license
excerpts and links are in [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES/](THIRD_PARTY_LICENSES/).

## Acknowledgements

PwP builds on [NVIDIA Cosmos](https://github.com/nvidia-cosmos/cosmos-transfer2.5) (Cosmos-Transfer2.5),
[Pi3](https://github.com/yyfz/Pi3) for point clouds, and
[Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) for captions. Dataset credits: 360-1M by Wallingford et al., the
[Waymo Open Dataset](https://waymo.com/open/) and [Argoverse 2](https://www.argoverse.org/).

## Citation

```bibtex
@article{lu2026pwp,
  title   = {{PwP}: Panoramas without Panoramas -- Camera-Controlled {360$^\circ$} Video from Any View via Perspective-Only Adaptation},
  author  = {Lu, Louison and Pan, Qi and Chen, Ting-Hsuan and Huang, Xinyu and He, Wenbin and Zhang, Hengyuan and Wu, Cho-Ying and Wang, Yue and Ren, Liu},
  journal = {arXiv preprint arXiv:2612.46997},
  year    = {2026}
}
```
