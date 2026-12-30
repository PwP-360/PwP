# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""The Cosmos request of one still observation and the launch of the PwP inference CLI.

The guided hardlock request uses an explicit negative prompt, masked frame-0 image context,
the complete PCD video as depth control (weight 1, no control mask), and the observation mask as
``guided_generation_mask`` on frame 0 only, eroded by ``erode_px``, step threshold 25, 93 frames, one
conditional frame. Inside that mask frame 0 is hard-locked to the observation; outside it the model
generates content in every frame, frame 0 included. ``resolution`` stays the runner's "720"; the PwP
pipeline replaces it with the native 1280x640 frame size and writes the result at the control size
(``keep_input_resolution``). Context mode guides appearance without a frame-0 latent lock.

The CLI (``scripts/pwp_infer_cli.py``) is launched under torchrun with one process from the repository root.
It uses the PwP sampler and takes ``--pwp-mask-pcd`` when the PCD control is
masked inside the pipeline with the frame-0 observation mask. The CLI takes
``--disable-guardrails`` only when asked for.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

from . import media
from .prompt_defaults import DEFAULT_NEGATIVE_PROMPT

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPT = "scripts/pwp_infer_cli.py"
EXPERIMENT = "pwp_geometry_inference_hardlock"
CONFIG_FILE = "cosmos_transfer2/pwp_geometry_config.py"
FRAME_SIZE = "1280x640"
REQUEST_NAME = "pwp"

# Inference defaults.
RESOLUTION = "720"
NUM_CONDITIONAL_FRAMES = 1
DEPTH_CONTROL_WEIGHT = 1.0
GUIDED_STEP_THRESHOLD = 25
HARDLOCK_FIRST_FRAME_ONLY = True
FRAME0_MODES = ("hardlock", "context")
MASTER_PORT = 12345
TIMEOUT_S = 86400
DEFAULT_LOCK_STEPS = 20
_DEFAULT_NEGATIVE_SUFFIX = ", pedestrians, people, person, crowd, walking people"
# Camera and image inputs only: a panorama keeps its own car body, so its prompt must not erase it.
EGO_VEHICLE_NEGATIVE = (
    "car hood, vehicle hood, bonnet, dashboard, the front of the ego car visible at the bottom of the frame. "
    "The ego vehicle's hood, bonnet, roof, roof rack, sunroof, dashboard or car body visible at the bottom of the frame. "
    "A car roof below the camera."
)
# Clear the enclosing torchrun state before launching the child.
_TORCHRUN_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "MASTER_ADDR", "MASTER_PORT",
                 "TORCHELASTIC_RUN_ID", "TORCHELASTIC_USE_AGENT_STORE", "TORCHELASTIC_RESTART_COUNT",
                 "TORCHELASTIC_MAX_RESTARTS")


Popen = subprocess.Popen  # the launcher's process factory (tests replace this name only)


class InferenceError(RuntimeError):
    """The Cosmos inference process failed or produced no valid video."""


def resolve_negative_prompt(prompt: str, override: str | None = None, input_mode: str | None = None) -> tuple[str, str]:
    """Return the negative prompt and its source for the final positive prompt."""
    default = DEFAULT_NEGATIVE_PROMPT + _DEFAULT_NEGATIVE_SUFFIX
    source = "default"
    if input_mode in ("cameras", "image"):
        default += ", " + EGO_VEHICLE_NEGATIVE
        source += "+ego_vehicle"
    if override and override.strip():
        default += ", " + override.strip()
        source += "+--negative_prompt"
    return default, source


def validate_frame0_options(frame0_mode: str, lock_steps: int | None) -> None:
    if frame0_mode not in FRAME0_MODES:
        raise ValueError(f"--frame0_mode must be one of {list(FRAME0_MODES)}, got {frame0_mode!r}")
    if lock_steps is not None:
        if frame0_mode != "hardlock":
            raise ValueError("--lock_steps requires --frame0_mode hardlock")
        if type(lock_steps) is not int or lock_steps < 0:
            raise ValueError(f"--lock_steps must be a nonnegative integer, got {lock_steps!r}")


def make_request(name: str, prompt: str, seed: int, guidance: float, steps: int, image_context, control_path,
                 mask_path, erode_px: int, frame_count: int = media.NUM_FRAMES, *,
                 negative_prompt: str | None = None, frame0_mode: str = "hardlock", mask_pcd: bool = False,
                 lock_steps: int | None = None) -> dict:
    """Request for no-video-path inference with the selected frame-0 conditioning."""
    validate_frame0_options(frame0_mode, lock_steps)
    if negative_prompt is None:
        negative_prompt, _ = resolve_negative_prompt(prompt)
    request = {
        "name": name,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "guidance": guidance,
        "image_context_path": str(Path(image_context).resolve()),
        "resolution": RESOLUTION,
        "max_frames": frame_count,
        "num_conditional_frames": (0 if frame0_mode == "context" else NUM_CONDITIONAL_FRAMES),
        "num_video_frames_per_chunk": frame_count,
        "num_steps": steps,
        "keep_input_resolution": True,
        "depth": {
            "control_path": str(Path(control_path).resolve()),
            "control_weight": DEPTH_CONTROL_WEIGHT,
            "mask_path": None,
            "mask_prompt": None,
        },
    }
    if frame0_mode == "hardlock":
        request["guided_generation_mask"] = str(Path(mask_path).resolve())
        request["guided_generation_mask_first_frame_only"] = HARDLOCK_FIRST_FRAME_ONLY
        request["guided_generation_mask_erode_px"] = erode_px
        request["guided_generation_step_threshold"] = GUIDED_STEP_THRESHOLD
        if lock_steps is not None and lock_steps != steps:
            request["lock_steps"] = lock_steps
    elif mask_pcd:
        request["pwp_pcd_mask"] = str(Path(mask_path).resolve())
    return request


def write_prompt_json(path, caption: str) -> Path:
    """``{"caption": ...}`` as the captioning tool wrote prompt files."""
    path = Path(path)
    path.write_text(json.dumps({"caption": caption}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_request_files(request: dict, work_dir) -> tuple[Path, Path]:
    """Pretty ``<name>.json`` (inspection) and compact one-line ``batch_requests.jsonl`` (the CLI input)."""
    work_dir = Path(work_dir)
    request_path = work_dir / f"{request['name']}.json"
    request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    spec_path = work_dir / "batch_requests.jsonl"
    with spec_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(json.loads(request_path.read_text(encoding="utf-8")), ensure_ascii=False,
                                separators=(",", ":")) + "\n")
    return request_path, spec_path


def prepare_image_context(work_dir, observation_png, mask_video) -> Path:
    """Build the masked frame-0 image context."""
    work_dir = Path(work_dir)
    rgb_frame = media.extract_first_frame(observation_png, work_dir / "rgb_frame0.png")
    mask_frame = media.extract_first_frame(mask_video, work_dir / "mask_frame0.png")
    return media.make_masked_frame(rgb_frame, mask_frame, work_dir / "masked_rgb_frame0.png")


def free_port(preferred: int = MASTER_PORT) -> int:
    """``preferred`` if it can be bound on localhost, else an OS-assigned free port."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("localhost", port))
            except OSError:
                continue
            return int(probe.getsockname()[1])
    raise InferenceError("No free TCP port for torchrun")


def build_command(spec_path, output_dir, checkpoint, mask_pcd: bool, guardrails: bool,
                  master_port: int = MASTER_PORT, python: str | None = None) -> list[str]:
    """torchrun (``python -m torch.distributed.run``) command of the inference CLI."""
    command = [python or sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "1",
               "--master_port", str(int(master_port)), CLI_SCRIPT, "-i", str(spec_path), "-o", str(output_dir),
               "--checkpoint-path", str(checkpoint), "--experiment", EXPERIMENT, "--config-file", CONFIG_FILE]
    if not guardrails:
        command.append("--disable-guardrails")
    if mask_pcd:
        command.append("--pwp-mask-pcd")
    return command


def child_environment(base: dict | None = None) -> dict:
    env = dict(os.environ if base is None else base)
    for key in _TORCHRUN_ENV:
        env.pop(key, None)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["COSMOS_INFERENCE_PROGRESS"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(part for part in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if part)
    return env


def launch(command: list[str], log_path, cwd=REPO_ROOT, env: dict | None = None, timeout_s: int = TIMEOUT_S,
           echo: bool = True) -> int:
    """Run the CLI, copying its output to ``log_path`` (and stdout); returns the exit code."""
    log_path = Path(log_path)
    with log_path.open("w", encoding="utf-8") as log:
        process = Popen(command, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, start_new_session=True)
        timed_out = threading.Event()

        def kill():
            timed_out.set()
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (OSError, AttributeError):
                process.kill()

        timer = threading.Timer(timeout_s, kill)
        timer.start()
        try:
            if process.stdout is not None:
                for line in process.stdout:
                    log.write(line)
                    if echo:
                        sys.stdout.write(line)
            return_code = process.wait()
        finally:
            timer.cancel()
    if timed_out.is_set():
        raise InferenceError(f"Cosmos inference timed out after {timeout_s}s; see {log_path.name}")
    return return_code


def log_tail(path, count: int = 30) -> str:
    path = Path(path)
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:])


def collect_output(output_dir, name: str = REQUEST_NAME) -> tuple[Path, dict]:
    """The generated ``<name>.mp4`` and selected metadata from the CLI's own record."""
    output_dir = Path(output_dir)
    video = output_dir / f"{name}.mp4"
    if not video.is_file() or video.stat().st_size == 0:
        raise InferenceError(f"Cosmos wrote no {video.name} (the guardrail may have blocked the prompt or video, "
                             "or inference failed); see the inference log")
    details = {}
    record_path = output_dir / "pwp_inference_record.json"
    if record_path.is_file():
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            record = {}
        for key in ("checkpoint_method", "sampler", "frame_size", "vae_w_padding", "sphere_pos_emb"):
            if key in record:
                details[key] = record[key]
    return video, details


__all__ = [
    "CLI_SCRIPT", "CONFIG_FILE", "DEFAULT_NEGATIVE_PROMPT", "DEPTH_CONTROL_WEIGHT", "EXPERIMENT", "FRAME_SIZE",
    "GUIDED_STEP_THRESHOLD",
    "HARDLOCK_FIRST_FRAME_ONLY", "InferenceError", "MASTER_PORT", "NUM_CONDITIONAL_FRAMES",
    "REPO_ROOT", "REQUEST_NAME", "RESOLUTION", "TIMEOUT_S", "build_command", "child_environment", "collect_output",
    "free_port", "launch", "log_tail", "make_request", "prepare_image_context", "resolve_negative_prompt",
    "write_prompt_json", "write_request_files",
]
