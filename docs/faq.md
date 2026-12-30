# FAQ and known problems

## Installation and environment

### `flash-attn` fails with `undefined symbol` after a `uv` command

Never use `uv run` in this repository. It re-syncs `.venv` without the CUDA extra and replaces torch,
and flash-attn then fails to load. Repair the environment with:

```bash
uv sync --extra=cu128
```

Run `bash install.sh` (`uv sync --extra=cu128`) for automatic captioning and the Gradio demo too.
Run the tools with `python` inside the activated environment (`source .venv/bin/activate`).
To install a tool such as the Hugging Face CLI, use `uv pip install`, not `uv run`.

### Can I wrap the commands in `torchrun`?

No. `pwp_run.py` and `pwp_train.py` start `torchrun` themselves. Run them with `python`.
`pwp_train.py` refuses to start inside `torchrun`.

### NCCL hangs or crashes on a single-GPU machine or container

For single-GPU NCCL troubleshooting, try these settings:

```bash
export NCCL_CUMEM_ENABLE=0 NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_NVLS_ENABLE=0
```

In a container that is limited to a subset of the host's CPUs, NCCL initialisation can also crash
until you set `NCCL_IGNORE_CPU_AFFINITY=1`.

### The job runs out of GPU memory right away

Check the used GPU memory before every job, not the utilization: on shared or rented machines memory
can be held by a process outside your container while utilization shows 0%.

```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

Inference needs a GPU with at least 64 GB of memory. A run takes roughly 20–25 minutes on a recent 80–96 GB GPU. The first run takes longer because it downloads weights and compiles kernels.

## First run

### The first run is slow and downloads a lot

The first run compiles kernels, populates local caches and downloads these files from Hugging Face:

- the NVIDIA components: the gated `nvidia/Cosmos-Predict2.5-2B` tokenizer and the public
  `nvidia/Cosmos-Reason1-7B` text encoder (the text encoder alone is about 16 GB);
- with the guardrails on (the default): `nvidia/Cosmos-Guardrail1` (NVIDIA license) and the public
  `Qwen/Qwen3Guard-Gen-0.6B` and `google/siglip-so400m-patch14-384`;
- the PwP checkpoint (5.5 GB, checked against its sha256);
- the Pi3 weights;
- with `--auto_prompt`, Qwen2.5-VL-7B-Instruct.

Later runs use the Hugging Face cache (`HF_HOME`).

### 401 or 403 errors from Hugging Face

Run `hf auth login`, then open each NVIDIA model page named in the error and accept the license there
with the same account. Inference needs the gated
[nvidia/Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) and, with the
guardrails on, [nvidia/Cosmos-Guardrail1](https://huggingface.co/nvidia/Cosmos-Guardrail1);
`nvidia/Cosmos-Reason1-7B` is public. The gated
[nvidia/Cosmos-Transfer2.5-2B](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B) is needed only
for Stage I training with the default `--init`.

### Which model identifiers do `--model` and `--init` accept?

Use `PwP-Stage1-360` or `PwP-Stage2-Driving` in scripts. Both `--model` and `--init` also accept
the Hugging Face repo IDs `LouisonLu/PwP-Stage1-360` and `LouisonLu/PwP-Stage2-Driving`.

## Inference

### Are results deterministic?

Use the same inputs, options, seed, GPU and software to compare runs.
`record.json` stores the seed and software versions.

### Frame 0 is not exactly my input everywhere

Inside the observed region frame 0 of `pwp.mp4` equals the observation (hardlock). Outside it, for a
single image or a rig with gaps, the model generates content in every frame, frame 0 included.
`record.json` reports `video.frame0_inside_observation_psnr`.

### `--erode_px` has no effect

On a full 360-degree input (`--erp`) the observation mask is all white, so erosion does nothing.
`record.json` says so in `inference.erode_note`.

### What do the guardrails do and may I turn them off?

The Cosmos safety guardrails are on by default. `--disable_guardrails` turns them off. Under the NVIDIA
Open Model License (section 2.1) you may do this only with a substantially similar guardrail of your
own; otherwise your rights under the license terminate.

### My multi-camera result is misaligned

The rig presets (`nuscenes6`, `waymo5`, `av2_ring7`) are nominal layouts, not calibration. Pass the
real calibration of your cameras with `--rig_json`. Nearby objects can still show small seams between
cameras (parallax), because the cameras are projected onto one sphere of radius
`sphere_radius_m` (default 100 m).

## Data preparation and training

### `Alignment requires >= 500 confident frame-0 pixels`

Alignment requires at least 500 pixels with frame-0 run confidence >= 0.3 and finite positive depths in both runs. Check their overlap and exposure. See
[data_preparation.md](data_preparation.md#coverage-requirement-and-the-alignment-failure).

### My mask videos decode as 253 instead of 255

Mask videos decode white as 253 or 255 depending on the ffmpeg build. Both are valid: the loader and
`--validate` treat values >= 128 as valid.

### `--resume` fails with `EADDRINUSE` right after I stopped training

The stopped run can hold its rendezvous port for a few seconds. Wait until no `pwp_train.py` or
`torchrun` process is left, then resume, or pass another `--master_port`.

### Does `--resume` reproduce an uninterrupted run?

No. Resume continues at the saved iteration with the model, EMA, optimizer and scheduler state, but the
data order and the random number streams restart. See
[training_stage2.md](training_stage2.md#resume).

### How do I run my trained checkpoint?

Convert it with `python scripts/convert_distcp_to_pt.py <checkpoint>/model <folder>` (not with
`uv run --script`), then pass `<folder>/model_ema_bf16.pt` to `--model` together with
`--preset PwP-Stage2-Driving` (Stage II) or `--preset PwP-Stage1-360` (Stage I). See
[training_stage2.md](training_stage2.md#convert-a-checkpoint-for-inference).
