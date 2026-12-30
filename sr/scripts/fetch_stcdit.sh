#!/usr/bin/env bash
# The STCDiT code (https://github.com/JyChen9811/STCDiT) is not stored in this repository. This script fetches it from
# its own repository at the pinned commit 7c4be6e and puts in place what the SR code needs:
#
#   sr/stcdit/diffsynth/                            STCDiT's pipelines and models          (unmodified)
#   sr/stcdit/Inference/video_motion_detection.py   the motion segmentation                (unmodified)
#   sr/train/train_stcdit_large.py                  STCDiT's train/train_wan_i2v_large.py with
#                                                   sr/train/train_stcdit_large.patch applied
#
#   bash sr/scripts/fetch_stcdit.sh            run once after cloning this repository (needs git; about 3 MB)
#   bash sr/scripts/fetch_stcdit.sh --check    compare what is in place with a fresh fetch, file by file
#
# Subset of diffsynth/: without tokenizer_configs/ (tokenizers of other models), compiled files and packaging metadata.
set -euo pipefail
COMMIT=7c4be6e2774b1bdf51658d1e495a0a3a3ace3772
URL=https://github.com/JyChen9811/STCDiT.git
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TRAIN_SRC=train/train_wan_i2v_large.py
TRAIN_DST="$HERE/train/train_stcdit_large.py"
command -v git > /dev/null || { echo "git is required"; exit 1; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
git -C "$TMP" init -q
git -C "$TMP" remote add origin "$URL"
git -C "$TMP" fetch -q --depth 1 origin "$COMMIT"
git -C "$TMP" checkout -q FETCH_HEAD
[ "$(git -C "$TMP" rev-parse HEAD)" = "$COMMIT" ] || { echo "unexpected commit"; exit 1; }
( cd "$TMP" && { git ls-files diffsynth | grep -v -E '^diffsynth/tokenizer_configs/|^diffsynth/diffsynth\.egg-info/|__pycache__|\.pyc$'; echo Inference/video_motion_detection.py; } > "$TMP/.files" )
git -C "$TMP" apply --whitespace=nowarn "$HERE/train/train_stcdit_large.patch"    # $TRAIN_SRC is now the patched training script
if [ "${1:-}" = "--check" ]; then
  bad=0; n=0
  while read -r f; do n=$((n + 1)); cmp -s "$TMP/$f" "$HERE/stcdit/$f" || { echo "differs or missing: stcdit/$f"; bad=$((bad + 1)); }; done < "$TMP/.files"
  n=$((n + 1)); cmp -s "$TMP/$TRAIN_SRC" "$TRAIN_DST" || { echo "differs or missing: train/train_stcdit_large.py"; bad=$((bad + 1)); }
  extra=$( (cd "$HERE/stcdit" && find diffsynth Inference -type f ! -name '*.pyc' ! -path '*/__pycache__/*' 2> /dev/null | sort) | comm -23 - <(sort "$TMP/.files") | wc -l | tr -d ' ')
  echo "$n files compared with STCDiT @ ${COMMIT:0:7}: $bad differ or are missing, $extra extra file(s) in sr/stcdit"
  [ "$bad" = 0 ] && [ "$extra" = 0 ]
else
  mkdir -p "$HERE/stcdit"
  while read -r f; do mkdir -p "$HERE/stcdit/$(dirname "$f")"; cp "$TMP/$f" "$HERE/stcdit/$f"; done < "$TMP/.files"
  cp "$TMP/$TRAIN_SRC" "$TRAIN_DST"
  echo "STCDiT @ ${COMMIT:0:7}: $(wc -l < "$TMP/.files" | tr -d ' ') files in sr/stcdit, training script in sr/train/train_stcdit_large.py"
fi
