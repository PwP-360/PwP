#!/usr/bin/env bash
# Install SR into ./sr/.venv with uv (Linux with an NVIDIA GPU).
#
#   bash sr/install.sh                 # CUDA 12.8 build (default)
#   SR_CUDA=cu126 bash sr/install.sh   # CUDA 12.6 build
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "error: SR needs Linux with an NVIDIA GPU (this system is $(uname -s))." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "error: nvidia-smi not found. Install the NVIDIA driver first." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv not found. Install it with the official installer, then rerun bash sr/install.sh:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

for cmd in git ffmpeg ffprobe; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "error: ${cmd} not found. Install it first." >&2
    exit 1
  fi
done

cuda="${SR_CUDA:-cu128}"
case "${cuda}" in
  cu118 | cu126 | cu128) ;;
  *)
    echo "error: SR_CUDA must be cu118, cu126 or cu128 (got '${cuda}')." >&2
    exit 1
    ;;
esac

if [[ ! -f sr/.venv/bin/python ]]; then
  uv venv -p 3.10 --seed sr/.venv
else
  echo "Reusing sr/.venv."
fi

sr/.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url "https://download.pytorch.org/whl/${cuda}"
sr/.venv/bin/python -m pip install -r sr/requirements.txt
bash sr/scripts/fetch_stcdit.sh
sr/.venv/bin/python sr/tests/selftest.py

cat <<EOF_NEXT

SR is installed in sr/.venv (CUDA build: ${cuda}). Next steps:
  1. source sr/.venv/bin/activate
  2. python sr/sr_infer.py --input outputs/erp_demo/pwp.mp4 --output outputs/erp_demo/pwp_4k.mp4

The first run downloads about 80 GB of model files from Hugging Face (no login).
EOF_NEXT
