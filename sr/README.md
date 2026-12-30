# 4K super-resolution for 360° videos (optional)

Upscales a 1024×512 equirectangular (ERP) 360° video, such as a PwP output, to 3840×1920. The left and right edges
stay continuous across the ±180° seam.

## Requirements

- Linux and one GPU with 96 GB of memory (recommended).
- About 80 GB of disk for the model files, downloaded on the first run.
- Plan for about 3.5 hours per 93-frame clip on one 96 GB GPU.
- `uv`, `git`, `ffmpeg` and `ffprobe` on PATH.

## Install

The script creates `sr/.venv` with Python 3.10, installs PyTorch and requirements, fetches the STCDiT code, and runs a self-check. Run from the repository root:

```bash
bash sr/install.sh
source sr/.venv/bin/activate
```

Set `SR_CUDA` to `cu118`, `cu126`, or `cu128` (default), for example: `SR_CUDA=cu126 bash sr/install.sh`.

## Run

```bash
python sr/sr_infer.py --input pwp.mp4 --output pwp_4k.mp4
```

- Input: a 1024×512 ERP `.mp4` with at least 9 frames. For other 2:1 sizes, add `--allow-resize`.
- Pass a folder as `--input` and `--output` to upscale several clips with one model load.
- `--offload` uses less GPU memory but runs slower.
- `python sr/sr_infer.py --help` lists every option.

The first run downloads the SR weights (2.6 GB) and the Wan2.1 base model (77 GB) from Hugging Face. No login is
needed.

Keep in mind:

- Audio is not copied.
- Very small text in the input cannot be recovered; the model may draw sharp but wrong letters.
- The model only supports 1024×512 → 3840×1920.

## Train your own SR model

You need your own 4K 360° clips (`.mp4`, exactly 93 frames, at least 3840 px wide, at least as many clips as GPUs)
and 60 to 65 GB of memory on each GPU. Each GPU trains on one clip per step, so the number of GPUs sets the batch size.

```bash
pip install -r sr/requirements-train.txt

# 1. clips -> training data
bash sr/train/prepare_data.sh --clips /data/clips_4k --out /data/sr_train

# 2. fine-tune (uses every visible GPU; --gpus N takes the first N)
bash sr/train/train.sh --tensors /data/sr_train/tensors --out /data/sr_run

# 3. upscale with your model
python sr/sr_infer.py --input in.mp4 --output out_4k.mp4 --checkpoint /data/sr_run/step2000.ckpt
```

Use a new `--out` folder for every training run. The options are listed at the top of `sr/train/train.sh`.

## Acknowledgements

Built on [STCDiT](https://github.com/JyChen9811/STCDiT),
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) and [Wan2.1](https://github.com/Wan-Video/Wan2.1).
See [NOTICE](NOTICE).
