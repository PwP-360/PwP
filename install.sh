#!/usr/bin/env bash
# Install PwP into ./.venv with uv (Linux with an NVIDIA GPU).
#
#   ./install.sh                         # CUDA 12.8 build (default)
#   PWP_CUDA_EXTRA=cu130 ./install.sh    # CUDA 13.0 build
#
# Never use `uv run` in this repo: it re-syncs the environment without the CUDA
# extra and swaps torch. If that happened, repair it with `uv sync --extra=cu128`.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "error: PwP needs Linux with an NVIDIA GPU (this system is $(uname -s))." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "error: nvidia-smi not found. Install the NVIDIA driver first." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv not found. Install it with the official installer, then rerun ./install.sh:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

cuda_extra="${PWP_CUDA_EXTRA:-cu128}"
case "${cuda_extra}" in
  cu128 | cu130) ;;
  *)
    echo "error: PWP_CUDA_EXTRA must be cu128 or cu130 (got '${cuda_extra}')." >&2
    exit 1
    ;;
esac

uv sync --extra="${cuda_extra}"

cat <<EOF

PwP is installed in .venv (CUDA extra: ${cuda_extra}). Next steps:
  1. source .venv/bin/activate
  2. hf auth login
  3. Accept the NVIDIA license on these Hugging Face model pages (same account):
       https://huggingface.co/nvidia/Cosmos-Predict2.5-2B (inference)
       https://huggingface.co/nvidia/Cosmos-Guardrail1 (guardrails, on by default)
       https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B (only for Stage I training with the default --init)

Warning: never use 'uv run' in this repo. It re-syncs without the CUDA extra and
swaps torch. If that happens, repair it with: uv sync --extra=${cuda_extra}
EOF
