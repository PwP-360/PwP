#!/usr/bin/env bash
# Fine-tune STCDiT-Large on prepared training tensors (prepare_data.sh).
#
#   bash sr/train/train.sh --tensors <data folder>/tensors --out <run folder>
#        [--steps 2000] [--ckpt-every 250] [--gpus N] [--seed 1] [--val <folder of held-out tensors>]
#        [--base-model <Wan2.1 folder>] [--init <large_5k.bin or another STCDiT-Large checkpoint>] [--list names.txt]
#
# Defaults: 2,000 steps, learning rate 5e-5, LoRA rank 128 / alpha 128 plus STCDiT's low-quality-input layers,
# batch 1 per GPU, crops of 7 x 60 x 120 latents, sampler seed 1, initial weights large_5k.bin. About 65 GB of GPU
# memory per GPU.
# --init: default = large_5k.bin, downloaded from ModelScope (junyangchen/STCDiT_ckpt). --list: clip names (one per line,
# as in <data folder>/names.txt) to train on; default = every tensor file in --tensors.
# Result: <run folder>/step<N>.ckpt, usable as  python sr/sr_infer.py --checkpoint <run folder>/step<N>.ckpt ...
# --steps has to be a multiple of --ckpt-every (the trainer saves every --ckpt-every steps). --gpus N uses the first N
# visible GPUs; there have to be at least as many clips as GPUs. Use an output directory containing no step*.ckpt files.
set -euo pipefail
TENSORS=; OUT=; BASE=; INIT=; LIST=; VAL=; STEPS=2000; CKPT=250; GPUS=; SEED=1
while [ $# -gt 0 ]; do
  case "$1" in
    --tensors) TENSORS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --base-model) BASE=$2; shift 2 ;;
    --init) INIT=$2; shift 2 ;;
    --list) LIST=$2; shift 2 ;;
    --val) VAL=$2; shift 2 ;;
    --steps) STEPS=$2; shift 2 ;;
    --ckpt-every) CKPT=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    *) sed -n 2,15p "$0"; exit 1 ;;
  esac
done
[ -n "$TENSORS" ] && [ -n "$OUT" ] || { sed -n 2,15p "$0"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"; SR="$(dirname "$HERE")"; PY="${PYTHON:-python}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"; TENSORS="$(cd "$TENSORS" && pwd)"
[ -s "$HERE/train_stcdit_large.py" ] || { echo "sr/train/train_stcdit_large.py is missing. Create it once with:  bash sr/scripts/fetch_stcdit.sh"; exit 1; }
case "$STEPS$CKPT$GPUS" in *[!0-9]*) echo "--steps, --ckpt-every and --gpus take whole numbers"; exit 1 ;; esac
[ "$CKPT" -gt 0 ] && [ $((STEPS % CKPT)) = 0 ] || { echo "--steps $STEPS is not a multiple of --ckpt-every $CKPT: step $STEPS would not be saved"; exit 1; }
if ls "$OUT"/step*.ckpt > /dev/null 2>&1; then echo "$OUT contains step*.ckpt files. Use an output directory without checkpoints."; exit 1; fi

# The trainer starts one process per visible GPU and the sampler deals each step's clips out to --gpus processes, so the
# two numbers have to agree: --gpus N on a machine with more GPUs hides all but the first N visible ones.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then VISIBLE=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c . || true)
else VISIBLE=$(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null | grep -c . || true); fi
[ "$VISIBLE" -gt 0 ] || { echo "no GPU visible (nvidia-smi, CUDA_VISIBLE_DEVICES)"; exit 1; }
[ -n "$GPUS" ] || GPUS=$VISIBLE
[ "$GPUS" -ge 1 ] && [ "$GPUS" -le "$VISIBLE" ] || { echo "--gpus $GPUS, but $VISIBLE GPU(s) are visible"; exit 1; }
if [ "$GPUS" -lt "$VISIBLE" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then CUDA_VISIBLE_DEVICES=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f1-"$GPUS")
  else CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | head -n "$GPUS" | tr -d ' ' | paste -sd, -); fi
  export CUDA_VISIBLE_DEVICES
fi

if [ -n "$BASE" ]; then [ -d "$BASE" ] || { echo "--base-model not found: $BASE"; exit 1; }; BASE="$(cd "$BASE" && pwd)"
else BASE="$("$PY" "$SR/weights.py" base)"; fi
[ -s "$BASE/diffusion_pytorch_model-00007-of-00007.safetensors" ] || { echo "base model folder incomplete: $BASE"; exit 1; }

# 1. initial weights without the "pipe.dit." prefix
INIT_PT="$OUT/init_dit.pt"
if [ -n "$INIT" ]; then   # An explicit --init takes precedence over the converted checkpoint.
  [ -s "$INIT" ] || { echo "--init not found: $INIT"; exit 1; }
  rm -f "$INIT_PT"
fi
if [ ! -s "$INIT_PT" ]; then
  if [ -z "$INIT" ]; then
    "$PY" - "$OUT/stcdit_ckpt" <<'PY'
import sys
from modelscope import snapshot_download
try:
    snapshot_download("junyangchen/STCDiT_ckpt", local_dir=sys.argv[1], allow_patterns=["large_5k.bin"])
except TypeError:
    snapshot_download("junyangchen/STCDiT_ckpt", local_dir=sys.argv[1], allow_file_pattern=["large_5k.bin"])
PY
    INIT="$OUT/stcdit_ckpt/large_5k.bin"
  fi
  "$PY" - "$INIT" "$INIT_PT" <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu")
out = {k.replace("pipe.dit.", "", 1): v for k, v in sd.items() if torch.is_tensor(v)}
torch.save(out, sys.argv[2]); print("initial weights:", len(out), "tensors from", sys.argv[1])
PY
fi

# 2. the folders the trainer reads, relative to its working folder: ./dataset/pth_file and ./validation_pth
W="${OUT:?}/work"
rm -rf "${W:?}/dataset" "${W:?}/validation_pth" "${W:?}/run"
mkdir -p "$W/dataset/pth_file" "$W/validation_pth"
n=0
if [ -n "$LIST" ]; then
  miss=0
  while read -r c; do [ -z "$c" ] && continue; c=$(echo "$c" | cut -f1)
    if [ -s "$TENSORS/$c.tensors.pth" ]; then ln -s "$TENSORS/$c.tensors.pth" "$W/dataset/pth_file/"; n=$((n + 1)); else miss=$((miss + 1)); echo "missing $c"; fi
  done < "$LIST"
  [ "$miss" = 0 ] || { echo "$miss tensor files of $LIST are missing"; exit 1; }
else
  for f in "$TENSORS"/*.tensors.pth; do [ -s "$f" ] || continue; ln -s "$f" "$W/dataset/pth_file/"; n=$((n + 1)); done
fi
[ "$n" -gt 0 ] || { echo "no tensor files in $TENSORS"; exit 1; }
[ "$n" -ge "$GPUS" ] || { echo "$n clip(s) for $GPUS GPU(s): every step takes one clip per GPU. Add clips or pass --gpus $n"; exit 1; }
ln -s "$(ls "$W"/dataset/pth_file/*.pth | head -1)" "$W/validation_pth/val.pth"

# 3. training
VCI=$STEPS; VAL_ENV=()
if [ -n "$VAL" ]; then
  VAL="$(cd "$VAL" && pwd)"; VCI=$CKPT
  VAL_ENV=(STC_VAL_DIR="$VAL" STC_VAL_PATIENCE=99 STC_VAL_LOG="$OUT/val.json" STC_STEP_OFFSET=0 STC_VAL_BASE=1)
fi
DIT="$(printf "$BASE/diffusion_pytorch_model-%05d-of-00007.safetensors," $(seq 1 7) | sed 's/,$//')"
echo "training: $n clips, $STEPS steps on $GPUS GPU(s), checkpoint every $CKPT, seed $SEED, validation: ${VAL:-off}"
( cd "$W" && env STC_CROP_T=7 STC_CROP_H=60 STC_CROP_W=120 STC_LOG_PATHS=1 STC_SAMPLER_SEED="$SEED" STC_SAMPLER_SKIP=0 \
    ${VAL_ENV[@]+"${VAL_ENV[@]}"} \
    "$PY" "$HERE/train_stcdit_large.py" --gpu_num "$GPUS" --task train --training_strategy auto \
    --dataset_path "$W/dataset" --train_architecture lora --lora_rank 128 --lora_alpha 128 \
    --dit_path "$DIT" --steps_per_epoch "$STEPS" --max_epochs 1 \
    --learning_rate 5e-5 --accumulate_grad_batches 1 --use_gradient_checkpointing --checkpoint_every_n_train_steps "$CKPT" \
    --video_batch_size_per_gpu 1 --image_batch_size_per_gpu 0 --pretrained_lora_path "$INIT_PT" \
    --output_path "$W/run" --val_check_interval "$VCI" ) 2>&1 | tee "$OUT/train.log"

# 4. checkpoints -> <run folder>/step<N>.ckpt
k=0; last=0
while IFS= read -r c; do
  s=$(basename "$c" | sed -E 's/.*step=([0-9]+).*/\1/'); cp "$c" "$OUT/step$s.ckpt"; k=$((k + 1))
  if [ "$s" -gt "$last" ]; then last=$s; fi
done < <(find "$W/run" -name '*.ckpt' | sort -V)
[ "$k" -gt 0 ] || { echo "no checkpoint was written, see $OUT/train.log"; exit 1; }
[ "$last" = "$STEPS" ] || { echo "the last checkpoint is step $last, not step $STEPS: the training stopped early, see $OUT/train.log"; exit 1; }
echo "done: $(ls "$OUT"/step*.ckpt | tr '\n' ' ')"
