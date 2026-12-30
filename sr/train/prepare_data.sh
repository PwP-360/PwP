#!/usr/bin/env bash
# Training data for the 360-degree SR fine-tune, from a folder of clips.
#
#   bash sr/train/prepare_data.sh --clips <folder of .mp4> --out <data folder> [--base-model <Wan2.1 folder>] [--clean]
#
# Each clip: an equirectangular video of exactly 93 frames, at least 3840 px wide. The whole frame is taken as the
# panorama and resized to 3840x1920 (360-degree videos are often stored stretched to 16:9); black bars at the top and
# bottom are cut off first when the picture between them is 2:1.
# Use one worker per visible GPU. Skip clips whose output file already exists.
#   1. degrade_inputs.py            <out>/lr_degraded/<clip>     the 1024x512 input after a Wan2.1 VAE round trip + x264 crf 25
#   2. prepare_tensors_degraded.py  <out>/tensors/<clip>.tensors.pth   the training tensors (about 75 MB per clip)
# --clean skips step 1 and trains on clean (area-downsampled) inputs instead (prepare_tensors.py).
# The base model is downloaded from the Hugging Face Hub when --base-model is not given (about 77 GB, see sr/weights.py).
set -euo pipefail
CLIPS=; OUT=; BASE=; CLEAN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --clips) CLIPS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --base-model) BASE=$2; shift 2 ;;
    --clean) CLEAN=1; shift ;;
    *) sed -n 2,13p "$0"; exit 1 ;;
  esac
done
[ -n "$CLIPS" ] && [ -n "$OUT" ] || { sed -n 2,13p "$0"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"; SR="$(dirname "$HERE")"; PY="${PYTHON:-python}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"; CLIPS="$(cd "$CLIPS" && pwd)"
if [ -n "$BASE" ]; then [ -d "$BASE" ] || { echo "--base-model not found: $BASE"; exit 1; }; BASE="$(cd "$BASE" && pwd)"
else BASE="$("$PY" "$SR/weights.py" base)"; fi
MODE=degraded; [ "$CLEAN" = 1 ] && MODE=clean    # one data folder holds one kind of input: finished clips are skipped by name
if [ -s "$OUT/input_mode.txt" ] && [ "$(cat "$OUT/input_mode.txt")" != "$MODE" ]; then
  echo "$OUT was prepared with $(cat "$OUT/input_mode.txt") inputs: use another --out folder for $MODE inputs"; exit 1
fi
echo "$MODE" > "$OUT/input_mode.txt"
[ -s "$BASE/Wan2.1_VAE.pth" ] && [ -s "$BASE/models_t5_umt5-xxl-enc-bf16.pth" ] || { echo "base model folder incomplete: $BASE"; exit 1; }
( cd "$CLIPS" && ls | grep -i '\.mp4$' | sort ) > "$OUT/names.txt"
N=$(wc -l < "$OUT/names.txt" | tr -d ' ')
[ "$N" -gt 0 ] || { echo "no .mp4 in $CLIPS"; exit 1; }
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')   # the GPUs the caller chose
else GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' '); fi
[ -n "$GPUS" ] || { echo "no GPU visible (nvidia-smi, CUDA_VISIBLE_DEVICES)"; exit 1; }
echo "$N clips | GPUs: $(echo $GPUS | tr '\n' ' ')| base model $BASE"

workers() {   # workers <tag> <command ...>: the command once per GPU, sharing the list through claim files
  local tag=$1; shift
  local claims="${OUT:?}/claims_$tag"
  rm -rf "$claims"; mkdir -p "$OUT/logs"
  local pids=()
  for g in $GPUS; do
    CUDA_VISIBLE_DEVICES=$g "$@" --claim-dir "$claims" --work "$OUT/work_${tag}_$g" > "$OUT/logs/${tag}_gpu$g.log" 2>&1 &
    pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  rm -rf "$claims"
  for g in $GPUS; do rm -rf "${OUT:?}/work_${tag}_$g"; done
  return $rc
}

if [ "$CLEAN" = 1 ]; then
  workers prep "$PY" "$HERE/prepare_tensors.py" --list "$OUT/names.txt" --src "$CLIPS" --out "$OUT/tensors" --base-model "$BASE" \
    || { echo "tensor preparation failed, see $OUT/logs"; exit 1; }
else
  workers degrade "$PY" "$HERE/degrade_inputs.py" --list "$OUT/names.txt" --src "$CLIPS" --out "$OUT/lr_degraded" --vae "$BASE/Wan2.1_VAE.pth" \
    || { echo "degradation failed, see $OUT/logs"; exit 1; }
  workers prep "$PY" "$HERE/prepare_tensors_degraded.py" --lr-dir "$OUT/lr_degraded" --list "$OUT/names.txt" --src "$CLIPS" \
    --out "$OUT/tensors" --base-model "$BASE" || { echo "tensor preparation failed, see $OUT/logs"; exit 1; }
fi
T=0   # only the clips of this run count: the folder may hold tensor files of other clips
while IFS= read -r c; do if [ -s "$OUT/tensors/$c.tensors.pth" ]; then T=$((T + 1)); fi; done < "$OUT/names.txt"
ALL=$(ls "$OUT/tensors" 2> /dev/null | grep -c '\.tensors\.pth$' || true)
echo "done: $T/$N tensor files in $OUT/tensors (failures, if any, are in $OUT/tensors/prep_log.jsonl and $OUT/logs)"
[ "$ALL" = "$T" ] || echo "note: $OUT/tensors also holds $((ALL - T)) tensor file(s) of other clips; to train on this run's clips only: train.sh --list $OUT/names.txt"
[ "$T" = "$N" ]
